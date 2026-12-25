"""Hardware detection, CPU vs. GPU benchmarking, and numerical equivalence verification."""

from __future__ import annotations

import argparse
import json
import os
import platform
import time
from pathlib import Path

import numpy as np
import psutil
import torch

from src.attacks import TRAINING_ATTACKS
from src.gpu_backend import GpuObjectiveEvaluator, batched_svd_torch
from src.optimization.objective import ObjectiveEvaluator, build_host_refs
from src.preprocessing import load_grayscale_image
from src.svd import svd_decompose
from src.watermark import generate_binary_watermark, prepare_watermark_payload


def get_hardware_report() -> dict[str, object]:
    """Collect CPU, RAM, Python, PyTorch, and CUDA GPU metadata."""
    vm = psutil.virtual_memory()
    cuda_ok = bool(torch.cuda.is_available())
    gpu_info: dict[str, object] | None = None
    if cuda_ok:
        props = torch.cuda.get_device_properties(0)
        gpu_info = {
            "name": props.name,
            "total_vram_gb": round(props.total_memory / (1024**3), 3),
            "multi_processor_count": int(props.multi_processor_count),
            "cuda_version": torch.version.cuda,
        }
    return {
        "platform": platform.platform(),
        "processor": platform.processor(),
        "cpu_logical_cores": os.cpu_count(),
        "ram_total_gb": round(vm.total / (1024**3), 3),
        "ram_available_gb": round(vm.available / (1024**3), 3),
        "torch_version": torch.__version__,
        "cuda_available": cuda_ok,
        "gpu": gpu_info,
    }


def benchmark_svd_and_matmul(n_mats: int = 16, size: int = 512) -> dict[str, object]:
    """Benchmark NumPy CPU vs PyTorch (CPU and CUDA if available) on batched SVD and matmul."""
    rng = np.random.default_rng(42)
    mats = rng.normal(0.0, 1.0, size=(n_mats, size, size)).astype(np.float64)

    # NumPy sequential SVD
    t0 = time.perf_counter()
    ref_s = np.stack([np.diag(svd_decompose(mats[i])[1]) for i in range(n_mats)], axis=0)
    t_np_svd = time.perf_counter() - t0

    # NumPy matmul
    t0 = time.perf_counter()
    _ = mats @ mats
    t_np_mm = time.perf_counter() - t0

    results: dict[str, object] = {
        "numpy_cpu_svd_sec": t_np_svd,
        "numpy_cpu_matmul_sec": t_np_mm,
    }

    for dev_name in (["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]):
        t0 = time.perf_counter()
        _, s_t, _ = batched_svd_torch(mats, device=dev_name)
        t_svd = time.perf_counter() - t0
        max_s_diff = float(np.max(np.abs(ref_s - s_t)))

        t_a = torch.as_tensor(mats, dtype=torch.float32, device=dev_name)
        if dev_name == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        _ = torch.bmm(t_a, t_a)
        if dev_name == "cuda":
            torch.cuda.synchronize()
        t_mm = time.perf_counter() - t0

        results[f"torch_{dev_name}_svd_sec"] = t_svd
        results[f"torch_{dev_name}_svd_max_diff"] = max_s_diff
        results[f"torch_{dev_name}_matmul_f32_sec"] = t_mm

    return results


def benchmark_evaluators(
    project_root: Path,
    image_names: list[str] | None = None,
    n_evals: int = 8,
) -> dict[str, object]:
    """Compare CPU ObjectiveEvaluator vs GpuObjectiveEvaluator for speed, memory, and numerical parity."""
    img_dir = project_root / "data" / "chestxray14" / "images"
    if image_names is None:
        splits_path = project_root / "results" / "optimization" / "patient_splits.json"
        if splits_path.is_file():
            image_names = json.loads(splits_path.read_text())["opt_images"]
        else:
            image_names = [p.name for p in sorted(img_dir.glob("*.png"))[:4]]

    imgs = [(name, load_grayscale_image(img_dir / name)) for name in image_names]
    refs = build_host_refs(imgs)
    payload = prepare_watermark_payload(
        generate_binary_watermark((64, 64), seed=42),
        subband_shape=refs[0][2].subbands["LL"].shape,
        scale=255.0,
    )

    test_alphas = [
        np.array([0.010, 0.010, 0.010, 0.010]),
        np.array([0.005, 0.015, 0.015, 0.015]),
        np.array([0.015, 0.0105, 0.0111, 0.0095]),
        np.array([0.012, 0.014, 0.016, 0.013]),
    ]

    proc = psutil.Process(os.getpid())

    # 1. Reference CPU evaluator
    rss_before_cpu = proc.memory_info().rss
    t0 = time.perf_counter()
    cpu_ev = ObjectiveEvaluator(refs, payload, attacks=TRAINING_ATTACKS, mode="robustness", attack_seed=42)
    cpu_init_sec = time.perf_counter() - t0
    rss_after_cpu = proc.memory_info().rss

    cpu_recs = []
    t0 = time.perf_counter()
    for i in range(n_evals):
        cpu_recs.append(cpu_ev.evaluate(test_alphas[i % len(test_alphas)]))
    cpu_eval_sec = (time.perf_counter() - t0) / float(n_evals)

    # 2. Torch / GPU evaluator
    target_dev = "cuda" if torch.cuda.is_available() else "cpu"
    if target_dev == "cuda":
        torch.cuda.reset_peak_memory_stats()
    rss_before_gpu = proc.memory_info().rss
    gpu_ev = GpuObjectiveEvaluator(
        refs, payload, attacks=TRAINING_ATTACKS, mode="robustness", attack_seed=42, device=target_dev
    )
    rss_after_gpu = proc.memory_info().rss

    # Warmup 1 call (CUDA kernel compilation/caching)
    _ = gpu_ev.evaluate(test_alphas[0])

    gpu_recs = []
    t0 = time.perf_counter()
    for i in range(n_evals):
        gpu_recs.append(gpu_ev.evaluate(test_alphas[i % len(test_alphas)]))
    gpu_eval_sec = (time.perf_counter() - t0) / float(n_evals)
    peak_vram_mb = (
        round(torch.cuda.max_memory_allocated() / (1024**2), 2) if target_dev == "cuda" else 0.0
    )
    gpu_ev.close()

    # Numerical equivalence across test vectors
    psnr_diffs = [abs(c.psnr_mean - g.psnr_mean) for c, g in zip(cpu_recs, gpu_recs)]
    ssim_diffs = [abs(c.ssim_mean - g.ssim_mean) for c, g in zip(cpu_recs, gpu_recs)]
    pnc_clean_diffs = [abs(c.pnc_clean_mean - g.pnc_clean_mean) for c, g in zip(cpu_recs, gpu_recs)]
    pnc_att_diffs = [abs(c.pnc_attack_mean - g.pnc_attack_mean) for c, g in zip(cpu_recs, gpu_recs)]
    obj_diffs = [abs(c.objective - g.objective) for c, g in zip(cpu_recs, gpu_recs)]
    per_attack_max_diff = max(
        abs(c.per_attack_pnc[k] - g.per_attack_pnc[k])
        for c, g in zip(cpu_recs, gpu_recs)
        for k in c.per_attack_pnc
    )

    faster_backend = "gpu_torch" if (target_dev == "cuda" and gpu_eval_sec < cpu_eval_sec * 0.9) else "cpu_numpy_cv2"
    return {
        "device_tested": target_dev,
        "n_images": len(imgs),
        "n_attacks": len(TRAINING_ATTACKS),
        "n_evals": n_evals,
        "cpu_init_sec": round(cpu_init_sec, 4),
        "cpu_sec_per_nfe": round(cpu_eval_sec, 4),
        "cpu_ram_delta_mb": round((rss_after_cpu - rss_before_cpu) / (1024**2), 2),
        "torch_init_sec": round(gpu_ev.init_time_sec, 4),
        "torch_sec_per_nfe": round(gpu_eval_sec, 4),
        "torch_cpu_ram_delta_mb": round((rss_after_gpu - rss_before_gpu) / (1024**2), 2),
        "torch_peak_vram_mb": peak_vram_mb,
        "speedup_vs_cpu": round(cpu_eval_sec / max(gpu_eval_sec, 1e-9), 3),
        "recommended_backend": faster_backend,
        "equivalence": {
            "max_abs_psnr_diff_db": float(max(psnr_diffs)),
            "max_abs_ssim_diff": float(max(ssim_diffs)),
            "max_abs_pnc_clean_diff": float(max(pnc_clean_diffs)),
            "max_abs_pnc_attack_mean_diff": float(max(pnc_att_diffs)),
            "max_abs_per_attack_pnc_diff": float(per_attack_max_diff),
            "max_abs_objective_diff": float(max(obj_diffs)),
        },
    }


def run_full_hardware_benchmark(project_root: Path, out_json: Path | None = None, n_evals: int = 8) -> dict[str, object]:
    """Run hardware detection, SVD/matmul microbenchmarks, and CPU vs GPU evaluator parity check."""
    report = {
        "hardware": get_hardware_report(),
        "microbenchmarks": benchmark_svd_and_matmul(),
        "evaluator_benchmark": benchmark_evaluators(project_root, n_evals=n_evals),
    }
    if out_json is not None:
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Hardware detection and CPU/GPU benchmark")
    parser.add_argument("--n-evals", type=int, default=6)
    parser.add_argument("--out", type=str, default="results/optimization/hardware_benchmark.json")
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parent.parent
    report = run_full_hardware_benchmark(project_root, out_json=project_root / args.out, n_evals=args.n_evals)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
