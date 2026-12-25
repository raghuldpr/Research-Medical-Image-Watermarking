"""Atomic checkpointing, RNG/algorithm state serialization, and duplicate-free result merging."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.optimization.budget_tracker import EvaluationRecord


def _json_default(obj: Any) -> Any:
    if isinstance(obj, np.ndarray):
        return {"__ndarray__": True, "dtype": str(obj.dtype), "data": obj.tolist()}
    if isinstance(obj, (np.floating, np.integer)):
        return obj.item()
    if isinstance(obj, Path):
        return str(obj)
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")


def _json_object_hook(dct: dict[str, Any]) -> Any:
    if dct.get("__ndarray__") is True:
        return np.array(dct["data"], dtype=np.dtype(dct["dtype"]))
    return dct


def atomic_write_json(path: Path | str, data: Any, indent: int | None = None) -> Path:
    """Atomically write JSON via temp file + fsync + os.replace to prevent corruption on disconnect."""
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(f".{dest.name}.tmp.{os.getpid()}")
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(data, f, default=_json_default, indent=indent)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, dest)
    return dest


def atomic_read_json(path: Path | str) -> Any:
    """Load JSON serialized with `_json_default` (restoring numpy arrays)."""
    p = Path(path)
    with p.open("r", encoding="utf-8") as f:
        return json.load(f, object_hook=_json_object_hook)


def atomic_write_csv(path: Path | str, df: pd.DataFrame) -> Path:
    """Atomically write a DataFrame to CSV via temp file + fsync + os.replace."""
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(f".{dest.name}.tmp.{os.getpid()}")
    with tmp.open("w", encoding="utf-8", newline="") as f:
        df.to_csv(f, index=False)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, dest)
    return dest


def serialize_evaluation_record(rec: EvaluationRecord) -> dict[str, Any]:
    """Serialize an EvaluationRecord cleanly for JSON checkpoint storage."""
    return {
        "nfe": int(rec.nfe),
        "alpha": rec.alpha.tolist(),
        "objective": float(rec.objective),
        "penalty_score": float(rec.penalty_score),
        "phi": float(rec.phi),
        "feasible": bool(rec.feasible),
        "psnr_mean": float(rec.psnr_mean),
        "psnr_min": float(rec.psnr_min),
        "ssim_mean": float(rec.ssim_mean),
        "ssim_min": float(rec.ssim_min),
        "pnc_clean_mean": float(rec.pnc_clean_mean),
        "unc_clean_mean": float(rec.unc_clean_mean),
        "ber_clean_mean": float(rec.ber_clean_mean),
        "ber_clean_max": float(rec.ber_clean_max),
        "pnc_attack_mean": float(rec.pnc_attack_mean),
        "pnc_attack_worst": float(rec.pnc_attack_worst),
        "ber_attack_mean": float(rec.ber_attack_mean),
        "ber_attack_worst": float(rec.ber_attack_worst),
        "per_attack_pnc": dict(rec.per_attack_pnc),
        "objectives_vec": rec.objectives_vec.tolist(),
        "eval_time_sec": float(rec.eval_time_sec),
    }


def deserialize_evaluation_record(data: dict[str, Any]) -> EvaluationRecord:
    """Restore an EvaluationRecord from serialized JSON dictionary."""
    return EvaluationRecord(
        nfe=int(data["nfe"]),
        alpha=np.asarray(data["alpha"], dtype=np.float64),
        objective=float(data["objective"]),
        penalty_score=float(data["penalty_score"]),
        phi=float(data["phi"]),
        feasible=bool(data["feasible"]),
        psnr_mean=float(data["psnr_mean"]),
        psnr_min=float(data["psnr_min"]),
        ssim_mean=float(data["ssim_mean"]),
        ssim_min=float(data["ssim_min"]),
        pnc_clean_mean=float(data["pnc_clean_mean"]),
        unc_clean_mean=float(data["unc_clean_mean"]),
        ber_clean_mean=float(data["ber_clean_mean"]),
        ber_clean_max=float(data["ber_clean_max"]),
        pnc_attack_mean=float(data["pnc_attack_mean"]),
        pnc_attack_worst=float(data["pnc_attack_worst"]),
        ber_attack_mean=float(data["ber_attack_mean"]),
        ber_attack_worst=float(data["ber_attack_worst"]),
        per_attack_pnc=dict(data["per_attack_pnc"]),
        objectives_vec=np.asarray(data["objectives_vec"], dtype=np.float64),
        eval_time_sec=float(data["eval_time_sec"]),
    )


def merge_run_csvs_dedup(csv_paths: list[Path], out_path: Path) -> pd.DataFrame:
    """Merge multiple run summary CSVs without duplicate (algorithm, seed, max_nfe) rows."""
    frames = [pd.read_csv(p) for p in csv_paths if p.is_file() and p.stat().st_size > 0]
    if not frames:
        return pd.DataFrame()
    merged = pd.concat(frames, ignore_index=True)
    key_cols = [c for c in ("stage", "algorithm", "seed", "max_nfe") if c in merged.columns]
    if key_cols:
        # Keep the record with highest budget_used if duplicates exist
        if "budget_used" in merged.columns:
            merged = merged.sort_values("budget_used", ascending=True)
        merged = merged.drop_duplicates(subset=key_cols, keep="last").reset_index(drop=True)
    atomic_write_csv(out_path, merged)
    return merged


def is_valid_completed_checkpoint(ckpt_path: Path, expected_max_nfe: int | None = None) -> bool:
    """Return True iff ckpt_path contains a complete, uncorrupted finished-run JSON."""
    if not ckpt_path.is_file():
        return False
    try:
        data = atomic_read_json(ckpt_path)
        summary = data.get("summary")
        if not isinstance(summary, dict):
            return False
        if "budget_used" not in summary or "best_objective" not in summary:
            return False
        return expected_max_nfe is None or int(summary["budget_used"]) >= int(expected_max_nfe)
    except (OSError, ValueError, KeyError, TypeError):
        return False
