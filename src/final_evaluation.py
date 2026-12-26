"""Modular end-to-end engine for fresh-patient final watermarking & decoder-fusion evaluation."""

from __future__ import annotations

import hashlib
import json
import math
import multiprocessing
import shutil
import tarfile
import time
import urllib.request
from collections.abc import Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from src.attacks import (
    FINAL_COMBINED_ATTACKS,
    FINAL_CURVE_ATTACKS,
    TRAINING_ATTACKS,
    AttackSpec,
    apply_attack,
)
from src.decoder_fusion import (
    DISCRETE_VOTE_METHODS,
    FUSION_METHODS,
    SINGLE_BAND_METHODS,
    FusionMethod,
    fuse_per_band_batch,
    fuse_per_band_watermarks,
)
from src.dwt import SUBBAND_NAMES, haar_idwt2
from src.embedding import HostReference, embed_watermark, precompute_host_svd
from src.extraction import extract_watermark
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
from src.preprocessing import load_grayscale_image
from src.watermark import (
    WatermarkPayload,
    generate_binary_watermark,
    prepare_watermark_payload,
)

NIH_IMAGES_001_URL = "https://nihcc.box.com/shared/static/vfk49d74nhbxq3nqjg0900w5nvkorp5c.gz"
FINAL_EVAL_ATTACKS: tuple[AttackSpec, ...] = (*FINAL_CURVE_ATTACKS, *FINAL_COMBINED_ATTACKS)


@dataclass(frozen=True)
class KeySpec:
    """Deterministic specification for one genuine or forged watermark key."""

    key_id: str
    seed: int
    ones_prob: float
    balance_group: str  # "balanced" | "sparse_20" | "dense_80"
    is_forged: bool
    payload: WatermarkPayload
    actual_ones_frac: float


@dataclass
class PatientKeyProjection:
    """Precomputed exact linear projection bases for one (patient, key) pair."""

    spec: KeySpec
    r_mats: tuple[np.ndarray, ...]  # 4 x (sub_w, wm_w)
    host_projs: tuple[np.ndarray, ...]  # 4 x (wm_h, wm_w)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def parse_chestxray14_patient_id(filename: str) -> int:
    """Parse integer patient ID from standard NIH ChestX-ray14 filename `00000089_000.png`."""
    stem = Path(filename).name
    prefix = stem.split("_", 1)[0]
    if not prefix.isdigit():
        raise ValueError(f"Unexpected ChestX-ray14 filename format: {filename}")
    return int(prefix)


def load_pilot_patient_ids(project_root: Path) -> set[int]:
    """Return the exact set of all 20 pilot patient IDs that must be excluded."""
    pids: set[int] = set()
    splits_path = project_root / "results" / "optimization" / "patient_splits.json"
    if splits_path.is_file():
        data = json.loads(splits_path.read_text())
        for key in ("opt_patients", "val_patients", "test_patients"):
            pids.update(int(p) for p in data.get(key, []))
    meta_path = project_root / "data" / "chestxray14" / "metadata.csv"
    if meta_path.is_file():
        df = pd.read_csv(meta_path)
        pids.update(int(p) for p in df["Patient ID"].unique())
    img_dir = project_root / "data" / "chestxray14" / "images"
    if img_dir.is_dir():
        for p in img_dir.glob("*.png"):
            pids.add(parse_chestxray14_patient_id(p.name))
    return pids


def fetch_and_cache_fresh_patients(
    project_root: Path,
    drive_cache_dir: Path,
    local_work_dir: Path,
    n_patients: int = 100,
    selection_seed: int = 2026,
    nih_url: str = NIH_IMAGES_001_URL,
    cleanup_tar: bool = True,
) -> dict[str, Any]:
    """Fetch fresh disjoint NIH ChestX-ray14 patients, verify integrity, and cache selected PNGs in Drive.

    Never writes into `project_root / 'data'`.
    """
    pilot_pids = load_pilot_patient_ids(project_root)
    if len(pilot_pids) < 20:
        raise RuntimeError(f"Expected 20 pilot patients in exclusion set, found {len(pilot_pids)}: {sorted(pilot_pids)}")

    drive_cache_dir.mkdir(parents=True, exist_ok=True)
    local_img_dir = local_work_dir / "images"
    local_img_dir.mkdir(parents=True, exist_ok=True)
    manifest_drive = drive_cache_dir / "fresh_patient_manifest.json"
    csv_drive = drive_cache_dir / "new_patient_ids.csv"

    # 1. Fast path: reuse verified Drive cache if present and strictly matching request
    if manifest_drive.is_file():
        cached = json.loads(manifest_drive.read_text())
        records = cached.get("patients", [])
        if (
            int(cached.get("selection_seed", -1)) == int(selection_seed)
            and len(records) == int(n_patients)
            and all((drive_cache_dir / "images" / r["filename"]).is_file() for r in records)
        ):
            ok = True
            for r in records:
                pid = int(r["patient_id"])
                if pid in pilot_pids:
                    raise RuntimeError(f"Cache leakage error: pilot patient {pid} present in cached manifest.")
                src_p = drive_cache_dir / "images" / r["filename"]
                if _sha256_file(src_p) != r["sha256"]:
                    ok = False
                    break
            if ok:
                for r in records:
                    dst_p = local_img_dir / r["filename"]
                    if not dst_p.is_file() or _sha256_file(dst_p) != r["sha256"]:
                        shutil.copy2(drive_cache_dir / "images" / r["filename"], dst_p)
                shutil.copy2(manifest_drive, local_work_dir / "fresh_patient_manifest.json")
                if csv_drive.is_file():
                    shutil.copy2(csv_drive, local_work_dir / "new_patient_ids.csv")
                return {**cached, "loaded_from_drive_cache": True, "local_img_dir": str(local_img_dir)}

    # 2. Download official NIH archive into local temporary storage (never inside project data/)
    tar_path = local_work_dir / "images_001.tar.gz"
    if not tar_path.is_file():
        tmp_tar = local_work_dir / "images_001.tar.gz.part"
        urllib.request.urlretrieve(nih_url, tmp_tar)
        tmp_tar.replace(tar_path)

    # 3. Index members, group by unique patient ID, exclude all 20 pilot patients
    pid_to_members: dict[int, list[tarfile.TarInfo]] = {}
    with tarfile.open(tar_path, "r:gz") as tf:
        for member in tf.getmembers():
            if not member.isfile() or not member.name.lower().endswith(".png"):
                continue
            fname = Path(member.name).name
            pid = parse_chestxray14_patient_id(fname)
            if pid in pilot_pids:
                continue
            pid_to_members.setdefault(pid, []).append(member)

        eligible_pids = sorted(pid_to_members.keys())
        if len(eligible_pids) < n_patients:
            raise RuntimeError(
                f"Requested {n_patients} fresh patients, but only {len(eligible_pids)} non-pilot patients found."
            )

        rng = np.random.default_rng(selection_seed)
        chosen_indices = rng.choice(len(eligible_pids), size=n_patients, replace=False)
        chosen_pids = sorted(eligible_pids[int(idx)] for idx in chosen_indices)
        assert set(chosen_pids).isdisjoint(pilot_pids)

        records = []
        drive_imgs_dir = drive_cache_dir / "images"
        drive_imgs_dir.mkdir(parents=True, exist_ok=True)
        for pid in chosen_pids:
            # Deterministic first image for the selected patient
            member = min(pid_to_members[pid], key=lambda m: Path(m.name).name)
            fname = Path(member.name).name
            extracted = tf.extractfile(member)
            if extracted is None:
                raise RuntimeError(f"Failed to read {member.name} from {tar_path}")
            raw_bytes = extracted.read()
            local_p = local_img_dir / fname
            local_p.write_bytes(raw_bytes)
            arr = load_grayscale_image(local_p)
            if arr.shape != (1024, 1024):
                local_p.unlink(missing_ok=True)
                raise ValueError(f"Expected 1024x1024 image for {fname}, got {arr.shape}")
            digest = _sha256_file(local_p)
            shutil.copy2(local_p, drive_imgs_dir / fname)
            records.append(
                {
                    "patient_id": int(pid),
                    "filename": fname,
                    "height": int(arr.shape[0]),
                    "width": int(arr.shape[1]),
                    "sha256": digest,
                }
            )

    if cleanup_tar and tar_path.is_file():
        tar_path.unlink()

    manifest = {
        "source_archive": "images_001.tar.gz",
        "nih_url": nih_url,
        "selection_seed": int(selection_seed),
        "n_patients": len(records),
        "excluded_pilot_patient_ids": sorted(pilot_pids),
        "patients": records,
    }
    atomic_write_json(drive_cache_dir / "fresh_patient_manifest.json", manifest)
    atomic_write_json(local_work_dir / "fresh_patient_manifest.json", manifest)
    df_ids = pd.DataFrame(records)
    atomic_write_csv(drive_cache_dir / "new_patient_ids.csv", df_ids)
    atomic_write_csv(local_work_dir / "new_patient_ids.csv", df_ids)
    return {**manifest, "loaded_from_drive_cache": False, "local_img_dir": str(local_img_dir)}


def build_final_key_suite(
    w_shape: tuple[int, int] = (64, 64),
    subband_shape: tuple[int, int] = (512, 512),
    scale: float = 255.0,
) -> tuple[list[KeySpec], list[KeySpec]]:
    """Build deterministic 20 genuine keys (balanced + 20% + 80% ones) and 20 forged keys."""
    genuine_defs: list[tuple[str, int, float, str]] = [
        ("g00_bal_s42", 42, 0.50, "balanced"),
        *[(f"g{i + 1:02d}_bal_s{101 + i}", 101 + i, 0.50, "balanced") for i in range(9)],
        *[(f"g{10 + i:02d}_p20_s{201 + i}", 201 + i, 0.20, "sparse_20") for i in range(5)],
        *[(f"g{15 + i:02d}_p80_s{301 + i}", 301 + i, 0.80, "dense_80") for i in range(5)],
    ]
    forged_defs: list[tuple[str, int, float, str]] = [
        *[(f"f{i:02d}_bal_s{5001 + i}", 5001 + i, 0.50, "balanced") for i in range(10)],
        *[(f"f{10 + i:02d}_p20_s{5011 + i}", 5011 + i, 0.20, "sparse_20") for i in range(5)],
        *[(f"f{15 + i:02d}_p80_s{5016 + i}", 5016 + i, 0.80, "dense_80") for i in range(5)],
    ]

    genuine: list[KeySpec] = []
    for key_id, seed, prob, grp in genuine_defs:
        w_bin = generate_binary_watermark(shape=w_shape, seed=seed, ones_prob=prob)
        payload = prepare_watermark_payload(w_bin, subband_shape=subband_shape, scale=scale)
        genuine.append(
            KeySpec(
                key_id=key_id,
                seed=seed,
                ones_prob=prob,
                balance_group=grp,
                is_forged=False,
                payload=payload,
                actual_ones_frac=float(np.mean(w_bin)),
            )
        )

    forged: list[KeySpec] = []
    for key_id, seed, prob, grp in forged_defs:
        w_bin = generate_binary_watermark(shape=w_shape, seed=seed, ones_prob=prob)
        payload = prepare_watermark_payload(w_bin, subband_shape=subband_shape, scale=scale)
        forged.append(
            KeySpec(
                key_id=key_id,
                seed=seed,
                ones_prob=prob,
                balance_group=grp,
                is_forged=True,
                payload=payload,
                actual_ones_frac=float(np.mean(w_bin)),
            )
        )
    return genuine, forged


def calibrate_psnr_matched_fixed_alpha(
    opt_images: Sequence[tuple[str, np.ndarray, HostReference]],
    payload: WatermarkPayload,
    target_psnr_mean: float,
    lo: float = 0.003,
    hi: float = 0.030,
    iters: int = 28,
) -> tuple[list[float], float]:
    """Tune uniform `[c, c, c, c]` on `opt_images` ONLY so mean PSNR matches `target_psnr_mean`."""

    def mean_psnr_for_c(c_val: float) -> float:
        a_dict = {b: c_val for b in SUBBAND_NAMES}
        vals = []
        for _, img, ref in opt_images:
            emb = embed_watermark(img, payload, a_dict, host_ref=ref)
            vals.append(compute_psnr(img, emb.watermarked_u8.astype(np.float64)))
        return float(np.mean(vals))

    a, b = float(lo), float(hi)
    # PSNR decreases monotonically with alpha
    for _ in range(iters):
        mid = 0.5 * (a + b)
        p_mid = mean_psnr_for_c(mid)
        if p_mid > target_psnr_mean:
            a = mid
        else:
            b = mid
    c_star = 0.5 * (a + b)
    achieved = mean_psnr_for_c(c_star)
    return [c_star, c_star, c_star, c_star], achieved


def select_best_single_subband_on_opt(
    opt_images: Sequence[tuple[str, np.ndarray, HostReference]],
    payload: WatermarkPayload,
    pso_alpha: Sequence[float],
    fixed_alpha: Sequence[float],
    attacks: Sequence[AttackSpec] = TRAINING_ATTACKS,
    attack_seed: int = 42,
) -> tuple[FusionMethod, dict[str, float]]:
    """Select the single sub-band decoder (`single_LL`, etc.) with highest mean pNC on `opt_images`."""
    scores: dict[str, list[float]] = {m: [] for m in SINGLE_BAND_METHODS}
    for alpha_vec in (pso_alpha, fixed_alpha):
        a_dict = alpha_vec_to_dict(np.asarray(alpha_vec, dtype=np.float64))
        for img_idx, (_, img, ref) in enumerate(opt_images):
            emb = embed_watermark(img, payload, a_dict, host_ref=ref)
            host_u8 = np.clip(np.rint(img), 0.0, 255.0).astype(np.uint8)
            for att_idx, spec in enumerate(attacks):
                att_u8, _ = apply_attack(emb.watermarked_u8, spec, host_u8=host_u8, seed=attack_seed + img_idx * 100 + att_idx)
                ext = extract_watermark(
                    att_u8.astype(np.float64),
                    ref,
                    a_dict,
                    payload.v_we_t,
                    w_shape=payload.w_bin.shape,
                    block_size=payload.block_size,
                )
                for m in SINGLE_BAND_METHODS:
                    band = m.removeprefix("single_")
                    scores[m].append(compute_pearson_nc(payload.w_scaled, ext.per_band_w255[band]))
    mean_scores = {m: float(np.mean(v)) for m, v in scores.items()}
    winner = max(SINGLE_BAND_METHODS, key=lambda m: mean_scores[m])
    return winner, mean_scores


def _make_pooling_matrix(wm_h: int, sub_h: int, block_size: int) -> np.ndarray:
    m_pool = np.zeros((wm_h, sub_h), dtype=np.float64)
    for r in range(wm_h):
        m_pool[r, block_size * r : block_size * (r + 1)] = 1.0 / float(block_size)
    return np.ascontiguousarray(m_pool)


def _precompute_patient_bases(
    host_ref: HostReference,
    genuine_keys: Sequence[KeySpec],
    forged_keys: Sequence[KeySpec],
) -> tuple[tuple[np.ndarray, ...], list[PatientKeyProjection], list[PatientKeyProjection]]:
    first = genuine_keys[0].payload
    wm_h, _ = first.w_bin.shape
    sub_h, _sub_w = first.w_exp.shape
    m_pool = _make_pooling_matrix(wm_h, sub_h, first.block_size)

    l_mats = tuple(np.ascontiguousarray(m_pool @ host_ref.u_mats[b].T) for b in SUBBAND_NAMES)

    gen_projs: list[PatientKeyProjection] = []
    for kspec in genuine_keys:
        p = kspec.payload
        r_list: list[np.ndarray] = []
        hp_list: list[np.ndarray] = []
        for idx, b in enumerate(SUBBAND_NAMES):
            r_mat = np.ascontiguousarray(host_ref.vt_mats[b].T @ p.v_we_t @ m_pool.T)
            hp_mat = np.ascontiguousarray(l_mats[idx] @ host_ref.subbands[b] @ r_mat)
            r_list.append(r_mat)
            hp_list.append(hp_mat)
        gen_projs.append(
            PatientKeyProjection(
                spec=kspec,
                r_mats=tuple(r_list),
                host_projs=tuple(hp_list),
            )
        )

    forg_projs: list[PatientKeyProjection] = []
    for fspec in forged_keys:
        p = fspec.payload
        r_list = []
        hp_list = []
        for idx, b in enumerate(SUBBAND_NAMES):
            r_mat = np.ascontiguousarray(host_ref.vt_mats[b].T @ p.v_we_t @ m_pool.T)
            hp_mat = np.ascontiguousarray(l_mats[idx] @ host_ref.subbands[b] @ r_mat)
            r_list.append(r_mat)
            hp_list.append(hp_mat)
        forg_projs.append(
            PatientKeyProjection(
                spec=fspec,
                r_mats=tuple(r_list),
                host_projs=tuple(hp_list),
            )
        )
    return l_mats, gen_projs, forg_projs


def _build_key_spatial_basis(host_ref: HostReference, payload: WatermarkPayload) -> np.ndarray:
    """Compute exact 4-band spatial embedding basis D_k = IDWT(U_k @ P_we @ V_k^T) in float64."""
    sub_h, sub_w = payload.w_exp.shape
    zeros = np.zeros((sub_h, sub_w), dtype=np.float64)
    d_list: list[np.ndarray] = []
    for b in SUBBAND_NAMES:
        b_k = host_ref.u_mats[b] @ payload.p_we @ host_ref.vt_mats[b]
        sb_map = {k: (b_k if k == b else zeros) for k in SUBBAND_NAMES}
        d_list.append(haar_idwt2(sb_map))
    return np.stack(d_list, axis=0)


def _fast_extract_per_band(
    subbands_u8: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    l_mats: tuple[np.ndarray, ...],
    key_proj: PatientKeyProjection,
    alpha_vec: np.ndarray,
) -> dict[str, np.ndarray]:
    out: dict[str, np.ndarray] = {}
    for idx, b in enumerate(SUBBAND_NAMES):
        a_k = float(alpha_vec[idx])
        if a_k > 0.0:
            out[b] = (l_mats[idx] @ subbands_u8[idx] @ key_proj.r_mats[idx] - key_proj.host_projs[idx]) / a_k
    return out


def verify_fast_vs_reference_equivalence(
    host_img: np.ndarray,
    alphas: Sequence[float],
    key_spec: KeySpec,
    methods: Sequence[FusionMethod],
    atol: float = 1e-8,
) -> float:
    """Assert exact numerical agreement between fast projection kernels and reference embed/extract."""
    a_vec = np.asarray(alphas, dtype=np.float64)
    a_dict = alpha_vec_to_dict(a_vec)
    host_ref = precompute_host_svd(host_img)
    l_mats, gen_projs, _ = _precompute_patient_bases(host_ref, [key_spec], [])
    kproj = gen_projs[0]

    # Reference embedding vs fast embedding
    emb_ref = embed_watermark(host_img, key_spec.payload, a_dict, host_ref=host_ref)
    d_stack = _build_key_spatial_basis(host_ref, key_spec.payload)
    wm_flt = np.asarray(host_img, dtype=np.float64) + np.tensordot(a_vec, d_stack, axes=(0, 0))
    wm_fast_u8 = np.clip(np.round(wm_flt), 0.0, 255.0).astype(np.uint8)
    max_diff = float(np.max(np.abs(wm_flt - emb_ref.watermarked_float)))
    assert max_diff < atol, f"Watermarked float diff {max_diff} >= {atol}"
    assert np.array_equal(wm_fast_u8, emb_ref.watermarked_u8), "Quantized uint8 watermarked image mismatch"
    subbands = _fast_haar_dwt2_u8(emb_ref.watermarked_u8)
    fast_pb = _fast_extract_per_band(subbands, l_mats, kproj, a_vec)
    ref_ext = extract_watermark(
        emb_ref.watermarked_u8.astype(np.float64),
        host_ref,
        a_dict,
        key_spec.payload.v_we_t,
        w_shape=key_spec.payload.w_bin.shape,
        block_size=key_spec.payload.block_size,
    )
    for b in SUBBAND_NAMES:
        d = float(np.max(np.abs(fast_pb[b] - ref_ext.per_band_w255[b])))
        max_diff = max(max_diff, d)
        assert d < atol, f"Subband {b} fast vs reference diff {d} >= {atol}"

    for m in methods:
        f_fast, b_fast, _, _ = fuse_per_band_watermarks(fast_pb, a_dict, method=m)
        f_ref, b_ref, _, _ = fuse_per_band_watermarks(ref_ext.per_band_w255, a_dict, method=m)
        d = float(np.max(np.abs(f_fast - f_ref)))
        max_diff = max(max_diff, d)
        assert d < atol, f"Fusion {m} diff {d} >= {atol}"
        assert np.array_equal(b_fast, b_ref), f"Binary mismatch for fusion {m}"
    # Also ensure wm_fast_u8 exists cleanly
    _ = wm_fast_u8
    return max_diff


def evaluate_single_patient(
    patient_id: int,
    image_path: Path,
    alpha_configs: Mapping[str, Sequence[float]],
    decoder_methods: Sequence[FusionMethod],
    genuine_keys: Sequence[KeySpec],
    forged_keys: Sequence[KeySpec],
    attacks: Sequence[AttackSpec] = FINAL_EVAL_ATTACKS,
    attack_seed: int = 42,
    threshold_pnc: float = 0.50,
    forged_attack_subset: Sequence[str] = ("clean", "curve_jpeg_qf50", "curve_gnoise_002", "comb_jpeg50_gnoise002"),
) -> dict[str, Any]:
    """Evaluate all alpha configs, decoder methods, 20+ genuine keys, 20 forged keys, and attacks for 1 patient."""
    t_patient_start = time.perf_counter()
    host_img = load_grayscale_image(image_path)
    host_u8 = np.clip(np.rint(host_img), 0.0, 255.0).astype(np.uint8)
    t_svd_start = time.perf_counter()
    host_ref = precompute_host_svd(host_img)
    l_mats, gen_projs, forg_projs = _precompute_patient_bases(host_ref, genuine_keys, forged_keys)
    precompute_time_sec = time.perf_counter() - t_svd_start

    host_f64 = np.asarray(host_img, dtype=np.float64)
    conditions: list[tuple[str, AttackSpec | None]] = [("clean", None), *[(s.name, s) for s in attacks]]
    forged_cond_set = set(forged_attack_subset)

    # Pre-concatenate forged key right-matrices per band for single-BLAS projection
    n_forged = len(forg_projs)
    wm_w = genuine_keys[0].payload.w_bin.shape[1] if genuine_keys else 64
    f_r_cat = [np.hstack([fp.r_mats[b_i] for fp in forg_projs]) for b_i in range(4)] if n_forged else []
    f_hp_cat = [np.hstack([fp.host_projs[b_i] for fp in forg_projs]) for b_i in range(4)] if n_forged else []

    quality_rows: list[dict[str, Any]] = []
    # Accumulate compact aggregates per (alpha_name, method, condition_name, balance_group)
    # to avoid multi-million-row raw output while retaining exact per-patient/attack/balance resolution.
    buckets: dict[tuple[str, str, str, str], dict[str, list[float]]] = {}
    forged_buckets: dict[tuple[str, str, str], dict[str, float]] = {}

    for k_idx, kproj in enumerate(gen_projs):
        kspec = kproj.spec
        d_stack = _build_key_spatial_basis(host_ref, kspec.payload)

        for alpha_name, alpha_seq in alpha_configs.items():
            a_vec = np.asarray(alpha_seq, dtype=np.float64)
            a_dict = alpha_vec_to_dict(a_vec)

            t_emb = time.perf_counter()
            wm_f64 = host_f64 + np.tensordot(a_vec, d_stack, axes=(0, 0))
            wm_u8 = np.clip(np.round(wm_f64), 0.0, 255.0).astype(np.uint8)
            embed_dt = time.perf_counter() - t_emb

            wm_f = wm_u8.astype(np.float64)
            psnr_val = compute_psnr(host_img, wm_f)
            ssim_val = compute_ssim(host_img, wm_f)
            quality_rows.append(
                {
                    "patient_id": int(patient_id),
                    "alpha_name": alpha_name,
                    "key_id": kspec.key_id,
                    "balance_group": kspec.balance_group,
                    "psnr": float(psnr_val),
                    "ssim": float(ssim_val),
                    "embed_time_sec": float(embed_dt),
                }
            )

            for cond_idx, (cond_name, spec) in enumerate(conditions):
                if spec is None:
                    att_u8 = wm_u8
                    att_dt = 0.0
                    family = "clean"
                    split = "clean"
                else:
                    t_att = time.perf_counter()
                    seed_local = int(attack_seed + patient_id * 1000 + k_idx * 37 + cond_idx)
                    att_u8, _ = apply_attack(wm_u8, spec, host_u8=host_u8, seed=seed_local)
                    att_dt = time.perf_counter() - t_att
                    family = spec.family
                    split = spec.split

                t_ext = time.perf_counter()
                subbands = _fast_haar_dwt2_u8(att_u8)
                per_band = _fast_extract_per_band(subbands, l_mats, kproj, a_vec)
                extract_base_dt = time.perf_counter() - t_ext

                t_fus = time.perf_counter()
                fused_batch = fuse_per_band_batch(per_band, a_dict, methods=decoder_methods)
                fus_dt = (time.perf_counter() - t_fus) / float(max(1, len(decoder_methods)))

                for method in decoder_methods:
                    fused_w255, ext_bin, _, _ = fused_batch[method]
                    pnc = compute_pearson_nc(kspec.payload.w_scaled, fused_w255)
                    ber = compute_ber(kspec.payload.w_bin, ext_bin)
                    det = 1.0 if pnc >= threshold_pnc else 0.0

                    bkey = (alpha_name, str(method), cond_name, kspec.balance_group)
                    slot = buckets.setdefault(
                        bkey,
                        {
                            "pnc": [],
                            "ber": [],
                            "det": [],
                            "attack_time_sec": [],
                            "extract_time_sec": [],
                            "meta_family_split": [family, split],  # type: ignore[list-item]
                        },
                    )
                    slot["pnc"].append(float(pnc))
                    slot["ber"].append(float(ber))
                    slot["det"].append(float(det))
                    slot["attack_time_sec"].append(float(att_dt))
                    slot["extract_time_sec"].append(float(extract_base_dt + fus_dt))

                # Forged-key evaluation on designated conditions via single BLAS projection + batch fusion
                if n_forged and cond_name in forged_cond_set:
                    proj_all_bands = [
                        (l_mats[b_i] @ subbands[b_i] @ f_r_cat[b_i] - f_hp_cat[b_i]) / float(a_vec[b_i])
                        for b_i in range(4)
                        if float(a_vec[b_i]) > 0.0
                    ]
                    active_b_names = [SUBBAND_NAMES[b_i] for b_i in range(4) if float(a_vec[b_i]) > 0.0]
                    for f_idx, fproj in enumerate(forg_projs):
                        c0 = f_idx * wm_w
                        c1 = c0 + wm_w
                        f_pb = {b_name: proj_all_bands[b_pos][:, c0:c1] for b_pos, b_name in enumerate(active_b_names)}
                        f_fused_batch = fuse_per_band_batch(f_pb, a_dict, methods=decoder_methods)
                        for method in decoder_methods:
                            f_w255, _, _, _ = f_fused_batch[method]
                            f_pnc = compute_pearson_nc(fproj.spec.payload.w_scaled, f_w255)
                            fkey = (alpha_name, str(method), cond_name)
                            fslot = forged_buckets.setdefault(
                                fkey,
                                {"n_trials": 0.0, "accepts": 0.0, "pnc_sum": 0.0, "pnc_max": -1.0},
                            )
                            fslot["n_trials"] += 1.0
                            if f_pnc >= threshold_pnc:
                                fslot["accepts"] += 1.0
                            fslot["pnc_sum"] += float(f_pnc)
                            fslot["pnc_max"] = max(fslot["pnc_max"], float(f_pnc))

    metric_rows: list[dict[str, Any]] = []
    for (alpha_name, method, cond_name, bal_grp), vals in buckets.items():
        fam, spl = vals["meta_family_split"]
        metric_rows.append(
            {
                "patient_id": int(patient_id),
                "alpha_name": alpha_name,
                "decoder_method": method,
                "attack_name": cond_name,
                "attack_family": fam,
                "attack_split": spl,
                "balance_group": bal_grp,
                "n_keys": len(vals["pnc"]),
                "pnc_mean": float(np.mean(vals["pnc"])),
                "ber_mean": float(np.mean(vals["ber"])),
                "detection_rate": float(np.mean(vals["det"])),
                "attack_time_sec_mean": float(np.mean(vals["attack_time_sec"])),
                "extract_time_sec_mean": float(np.mean(vals["extract_time_sec"])),
            }
        )

    forged_rows: list[dict[str, Any]] = []
    for (alpha_name, method, cond_name), fvals in forged_buckets.items():
        n_tr = int(fvals["n_trials"])
        acc = int(fvals["accepts"])
        forged_rows.append(
            {
                "patient_id": int(patient_id),
                "alpha_name": alpha_name,
                "decoder_method": method,
                "attack_name": cond_name,
                "n_forged_trials": n_tr,
                "forged_accepts": acc,
                "far": acc / float(max(1, n_tr)),
                "forged_pnc_mean": fvals["pnc_sum"] / float(max(1, n_tr)),
                "forged_pnc_max": fvals["pnc_max"],
            }
        )

    total_time = time.perf_counter() - t_patient_start
    return {
        "patient_id": int(patient_id),
        "filename": image_path.name,
        "precompute_time_sec": float(precompute_time_sec),
        "total_patient_time_sec": float(total_time),
        "quality_rows": quality_rows,
        "metric_rows": metric_rows,
        "forged_rows": forged_rows,
    }


def _paired_wilcoxon_row(
    name: str,
    family: str,
    x_label: str,
    y_label: str,
    x_vals: np.ndarray,
    y_vals: np.ndarray,
    threshold_gain: float | None = None,
    seed: int = 42,
) -> dict[str, Any]:
    diff = np.asarray(x_vals, dtype=np.float64) - np.asarray(y_vals, dtype=np.float64)
    n = len(diff)
    ci_lo, ci_hi = bootstrap_mean_ci(diff, n_boot=5000, seed=seed)
    if np.all(np.abs(diff) <= 1e-15):
        stat, p_raw = 0.0, 1.0
    else:
        res = wilcoxon(x_vals, y_vals, zero_method="wilcox", alternative="two-sided")
        stat, p_raw = float(res.statistic), float(res.pvalue)
    eff = rank_biserial_correlation(x_vals, y_vals)
    mean_gain = float(np.mean(diff))
    return {
        "comparison": name,
        "family": family,
        "arm_plus": x_label,
        "arm_minus": y_label,
        "n_patients": int(n),
        "mean_plus": float(np.mean(x_vals)),
        "mean_minus": float(np.mean(y_vals)),
        "mean_gain": mean_gain,
        "median_gain": float(np.median(diff)),
        "ci95_low": float(ci_lo),
        "ci95_high": float(ci_hi),
        "wilcoxon_stat": stat,
        "p_raw": p_raw,
        "rank_biserial": float(eff),
        "required_min_gain": threshold_gain if threshold_gain is not None else float("nan"),
        "meets_gain_threshold": (mean_gain >= threshold_gain) if threshold_gain is not None else None,
    }


def compute_final_statistics(
    metric_df: pd.DataFrame,
    best_single_method: str,
    fusion_min_gain: float = 0.05,
    pso_min_gain: float = 0.01,
    alpha_sig: float = 0.05,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Aggregate ONE value per patient per (alpha_name, decoder_method) across attacks & keys, then run paired tests."""
    att_only = metric_df[metric_df["attack_name"] != "clean"].copy()
    # Weighted mean over keys within each balance_group, then equal/key-count weighted average across attacks & keys
    att_only["weighted_pnc"] = att_only["pnc_mean"] * att_only["n_keys"]
    att_only["weighted_ber"] = att_only["ber_mean"] * att_only["n_keys"]
    att_only["weighted_det"] = att_only["detection_rate"] * att_only["n_keys"]

    per_pat = (
        att_only.groupby(["patient_id", "alpha_name", "decoder_method"], as_index=False)
        .agg(
            n_obs=("n_keys", "sum"),
            sum_pnc=("weighted_pnc", "sum"),
            sum_ber=("weighted_ber", "sum"),
            sum_det=("weighted_det", "sum"),
        )
    )
    per_pat["patient_mean_pnc"] = per_pat["sum_pnc"] / per_pat["n_obs"]
    per_pat["patient_mean_ber"] = per_pat["sum_ber"] / per_pat["n_obs"]
    per_pat["patient_mean_det"] = per_pat["sum_det"] / per_pat["n_obs"]
    per_pat["arm"] = per_pat["alpha_name"] + "::" + per_pat["decoder_method"]

    pivot = per_pat.pivot(index="patient_id", columns="arm", values="patient_mean_pnc").dropna(axis=0, how="any")

    primary_specs = [
        ("B - A (Fusion on Fixed)", "primary_2x2", "fixed_alpha::reliability_fisher_centered", "fixed_alpha::equal", fusion_min_gain),
        ("D - C (Fusion on PSO)", "primary_2x2", "pso_alpha::reliability_fisher_centered", "pso_alpha::equal", fusion_min_gain),
        ("C - A (PSO on Equal)", "primary_2x2", "pso_alpha::equal", "fixed_alpha::equal", pso_min_gain),
        ("D - B (PSO on Fusion)", "primary_2x2", "pso_alpha::reliability_fisher_centered", "fixed_alpha::reliability_fisher_centered", pso_min_gain),
    ]

    ablation_methods = [*[m for m in FUSION_METHODS if m != "reliability_fisher_centered"], *DISCRETE_VOTE_METHODS, best_single_method]
    ablation_specs: list[tuple[str, str, str, str, float | None]] = [
        (
            f"PSO: fisher_centered vs {m}",
            "fusion_ablation",
            "pso_alpha::reliability_fisher_centered",
            f"pso_alpha::{m}",
            None,
        )
        for m in ablation_methods
    ]
    # Explicit centering & Fisher isolation contrasts
    ablation_specs.extend(
        [
            ("PSO Centering Check: equal_centered vs equal", "mechanism_isolation", "pso_alpha::equal_centered", "pso_alpha::equal", None),
            ("PSO Fisher Check: reliability_fisher vs equal", "mechanism_isolation", "pso_alpha::reliability_fisher", "pso_alpha::equal", None),
            ("PSO Centering on Fisher: fisher_centered vs fisher", "mechanism_isolation", "pso_alpha::reliability_fisher_centered", "pso_alpha::reliability_fisher", None),
        ]
    )

    rows: list[dict[str, Any]] = []
    for name, fam, col_x, col_y, thresh in [*primary_specs, *ablation_specs]:
        if col_x not in pivot.columns or col_y not in pivot.columns:
            continue
        rows.append(
            _paired_wilcoxon_row(
                name,
                fam,
                col_x,
                col_y,
                pivot[col_x].to_numpy(dtype=np.float64),
                pivot[col_y].to_numpy(dtype=np.float64),
                threshold_gain=thresh,
            )
        )

    stats_df = pd.DataFrame(rows)
    if not stats_df.empty:
        # Holm-Bonferroni separately within each hypothesis family
        p_holm_all = np.ones(len(stats_df), dtype=np.float64)
        for fam in stats_df["family"].unique():
            mask = stats_df["family"] == fam
            sub = stats_df[mask]
            raw_map = {str(row["comparison"]): float(row["p_raw"]) for _, row in sub.iterrows()}
            adj_map = holm_bonferroni_correction(raw_map)
            for idx in sub.index:
                p_holm_all[idx] = adj_map[str(stats_df.loc[idx, "comparison"])]
        stats_df["p_holm"] = p_holm_all
        stats_df["significant_holm_005"] = stats_df["p_holm"] < alpha_sig

    # Evaluate formal success criteria
    def _check(comp_prefix: str) -> tuple[bool, dict[str, Any]]:
        sub = stats_df[stats_df["comparison"].str.startswith(comp_prefix)]
        if sub.empty:
            return False, {}
        r = sub.iloc[0].to_dict()
        passed = bool(r["meets_gain_threshold"]) and bool(r["significant_holm_005"])
        return passed, r

    ok_ba, r_ba = _check("B - A")
    ok_dc, r_dc = _check("D - C")
    ok_ca, r_ca = _check("C - A")
    ok_db, r_db = _check("D - B")
    verdict = {
        "n_patients": len(pivot),
        "fusion_criterion_passed": bool(ok_ba and ok_dc),
        "pso_criterion_passed": bool(ok_ca and ok_db),
        "details": {"B_minus_A": r_ba, "D_minus_C": r_dc, "C_minus_A": r_ca, "D_minus_B": r_db},
    }
    return per_pat, stats_df, verdict


def compute_empirical_rate_summary(
    metric_df: pd.DataFrame,
    forged_df: pd.DataFrame,
    best_single_method: str,
) -> pd.DataFrame:
    """Summarize detection rate / FRR and forged-key FAR with Wilson & Clopper-Pearson 95% CIs."""
    rows: list[dict[str, Any]] = []
    # Detection / FRR from metric_df
    for (alpha_name, method, split_grp), sub in metric_df.assign(
        split_grp=np.where(metric_df["attack_name"] == "clean", "clean", "attacked")
    ).groupby(["alpha_name", "decoder_method", "split_grp"]):
        n = int(sub["n_keys"].sum())
        k_det = round(float((sub["detection_rate"] * sub["n_keys"]).sum()))
        k_det = max(0, min(n, k_det))
        k_frr = n - k_det
        w_det = wilson_ci(k_det, n)
        cp_frr = clopper_pearson_ci(k_frr, n)
        rows.append(
            {
                "alpha_name": alpha_name,
                "decoder_method": method,
                "eval_type": f"genuine_{split_grp}",
                "n_trials": n,
                "positive_or_accepts": k_det,
                "rate": k_det / float(n),
                "frr": k_frr / float(n),
                "ci95_low": float(w_det[0]),
                "ci95_high": float(w_det[1]),
                "frr_cp_low": float(cp_frr[0]),
                "frr_cp_high": float(cp_frr[1]),
                "is_best_single_subband": bool(method == best_single_method),
            }
        )
    if not forged_df.empty:
        for (alpha_name, method), sub in forged_df.groupby(["alpha_name", "decoder_method"]):
            n = int(sub["n_forged_trials"].sum())
            acc = int(sub["forged_accepts"].sum())
            w_far = wilson_ci(acc, n)
            cp_far = clopper_pearson_ci(acc, n)
            rows.append(
                {
                    "alpha_name": alpha_name,
                    "decoder_method": method,
                    "eval_type": "forged_keys",
                    "n_trials": n,
                    "positive_or_accepts": acc,
                    "rate": acc / float(n),
                    "frr": float("nan"),
                    "ci95_low": float(w_far[0]),
                    "ci95_high": float(w_far[1]),
                    "frr_cp_low": float(cp_far[0]),
                    "frr_cp_high": float(cp_far[1]),
                    "is_best_single_subband": bool(method == best_single_method),
                }
            )
    return pd.DataFrame(rows)


def _evaluate_patient_worker(args: tuple[Any, ...]) -> dict[str, Any]:
    (
        pid,
        image_path,
        alpha_configs,
        decoders,
        attacks,
        attack_seed,
        threshold_pnc,
    ) = args
    genuine_keys, forged_keys = build_final_key_suite()
    return evaluate_single_patient(
        patient_id=pid,
        image_path=image_path,
        alpha_configs=alpha_configs,
        decoder_methods=decoders,
        genuine_keys=genuine_keys,
        forged_keys=forged_keys,
        attacks=attacks,
        attack_seed=attack_seed,
        threshold_pnc=threshold_pnc,
    )


def run_evaluation_cohort(
    patient_records: Sequence[Mapping[str, Any]],
    img_dir: Path,
    checkpoint_dir: Path,
    results_dir: Path,
    alpha_configs: Mapping[str, Sequence[float]],
    best_single_method: FusionMethod,
    threshold_pnc: float = 0.50,
    attack_seed: int = 42,
    fusion_min_gain: float = 0.05,
    pso_min_gain: float = 0.01,
    smoke_test_parity_check: bool = False,
    max_workers: int = 1,
) -> dict[str, Any]:
    """Run checkpointed patient-by-patient evaluation over a cohort and save merged CSV/JSON reports."""
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    genuine_keys, forged_keys = build_final_key_suite()
    decoders: tuple[FusionMethod, ...] = (*FUSION_METHODS, *DISCRETE_VOTE_METHODS, best_single_method)

    if smoke_test_parity_check and patient_records:
        first_img = load_grayscale_image(img_dir / str(patient_records[0]["filename"]))
        max_parity_diff = max(
            verify_fast_vs_reference_equivalence(first_img, alpha_configs["pso_alpha"], genuine_keys[0], decoders),
            verify_fast_vs_reference_equivalence(first_img, alpha_configs["fixed_alpha"], genuine_keys[10], decoders),
        )
    else:
        max_parity_diff = float("nan")

    all_patient_outputs: list[dict[str, Any]] = []
    pending: list[tuple[int, str]] = []
    t_cohort_start = time.perf_counter()

    for rec in patient_records:
        pid = int(rec["patient_id"])
        fname = str(rec["filename"])
        ckpt_path = checkpoint_dir / f"patient_{pid:08d}.json"
        if ckpt_path.is_file():
            loaded = json.loads(ckpt_path.read_text())
            if int(loaded.get("patient_id", -1)) == pid and loaded.get("metric_rows"):
                all_patient_outputs.append(loaded)
                continue
        pending.append((pid, fname))

    done_cnt = len(all_patient_outputs)
    if max_workers > 1 and len(pending) > 1:
        mp_ctx = multiprocessing.get_context("spawn")
        tasks = [
            (pid, img_dir / fname, dict(alpha_configs), decoders, FINAL_EVAL_ATTACKS, attack_seed, threshold_pnc)
            for pid, fname in pending
        ]
        with ProcessPoolExecutor(max_workers=int(max_workers), mp_context=mp_ctx) as ex:
            futs = {ex.submit(_evaluate_patient_worker, t): t[0] for t in tasks}
            for fut in as_completed(futs):
                res = fut.result()
                pid = int(res["patient_id"])
                atomic_write_json(checkpoint_dir / f"patient_{pid:08d}.json", res)
                all_patient_outputs.append(res)
                done_cnt += 1
                elapsed = time.perf_counter() - t_cohort_start
                print(
                    f"[{done_cnt}/{len(patient_records)}] patient={pid:08d} "
                    f"dt={res['total_patient_time_sec']:.2f}s elapsed={elapsed:.1f}s",
                    flush=True,
                )
    else:
        for pid, fname in pending:
            res = evaluate_single_patient(
                patient_id=pid,
                image_path=img_dir / fname,
                alpha_configs=alpha_configs,
                decoder_methods=decoders,
                genuine_keys=genuine_keys,
                forged_keys=forged_keys,
                attacks=FINAL_EVAL_ATTACKS,
                attack_seed=attack_seed,
                threshold_pnc=threshold_pnc,
            )
            atomic_write_json(checkpoint_dir / f"patient_{pid:08d}.json", res)
            all_patient_outputs.append(res)
            done_cnt += 1
            elapsed = time.perf_counter() - t_cohort_start
            print(
                f"[{done_cnt}/{len(patient_records)}] patient={pid:08d} "
                f"dt={res['total_patient_time_sec']:.2f}s elapsed={elapsed:.1f}s",
                flush=True,
            )

    all_patient_outputs.sort(key=lambda r: int(r["patient_id"]))

    qual_df = pd.DataFrame([r for p in all_patient_outputs for r in p["quality_rows"]])
    metric_df = pd.DataFrame([r for p in all_patient_outputs for r in p["metric_rows"]])
    forged_df = pd.DataFrame([r for p in all_patient_outputs for r in p["forged_rows"]])
    timing_df = pd.DataFrame(
        [
            {
                "patient_id": p["patient_id"],
                "filename": p["filename"],
                "precompute_time_sec": p["precompute_time_sec"],
                "total_patient_time_sec": p["total_patient_time_sec"],
            }
            for p in all_patient_outputs
        ]
    )

    per_pat_df, stats_df, verdict = compute_final_statistics(
        metric_df,
        best_single_method=str(best_single_method),
        fusion_min_gain=fusion_min_gain,
        pso_min_gain=pso_min_gain,
    )
    rate_df = compute_empirical_rate_summary(metric_df, forged_df, str(best_single_method))

    # Per-attack and worst-case summary across patients
    metric_df["weighted_pnc"] = metric_df["pnc_mean"] * metric_df["n_keys"]
    metric_df["weighted_ber"] = metric_df["ber_mean"] * metric_df["n_keys"]
    metric_df["weighted_det"] = metric_df["detection_rate"] * metric_df["n_keys"]
    per_attack_df = (
        metric_df.groupby(["alpha_name", "decoder_method", "attack_name", "attack_family", "attack_split"], as_index=False)
        .agg(n_obs=("n_keys", "sum"), s_pnc=("weighted_pnc", "sum"), s_ber=("weighted_ber", "sum"), s_det=("weighted_det", "sum"))
    )
    per_attack_df["pnc_mean"] = per_attack_df["s_pnc"] / per_attack_df["n_obs"]
    per_attack_df["ber_mean"] = per_attack_df["s_ber"] / per_attack_df["n_obs"]
    per_attack_df["detection_rate"] = per_attack_df["s_det"] / per_attack_df["n_obs"]

    atomic_write_csv(results_dir / "quality_metrics.csv", qual_df)
    atomic_write_csv(results_dir / "per_patient_attack_metrics.csv", metric_df.drop(columns=["weighted_pnc", "weighted_ber", "weighted_det"]))
    atomic_write_csv(results_dir / "per_attack_summary.csv", per_attack_df)
    atomic_write_csv(results_dir / "forged_key_trials.csv", forged_df)
    atomic_write_csv(results_dir / "patient_level_arms.csv", per_pat_df)
    atomic_write_csv(results_dir / "statistical_tests.csv", stats_df)
    atomic_write_csv(results_dir / "empirical_rates_ci.csv", rate_df)
    atomic_write_csv(results_dir / "patient_runtime.csv", timing_df)
    summary = {
        "n_patients": len(all_patient_outputs),
        "max_fast_vs_ref_diff": None if math.isnan(max_parity_diff) else float(max_parity_diff),
        "median_patient_time_sec": float(timing_df["total_patient_time_sec"].median()),
        "mean_patient_time_sec": float(timing_df["total_patient_time_sec"].mean()),
        "total_cohort_wall_sec": float(timing_df["total_patient_time_sec"].sum()),
        "verdict": verdict,
    }
    atomic_write_json(results_dir / "final_summary.json", summary)
    return summary
