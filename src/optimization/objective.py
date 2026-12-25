"""Shared watermarking objective evaluator supporting recovery, robustness, multi-objective,
and attack-aware adaptive formulations with exact algebraic DWT-SVD precomputation.
"""

from __future__ import annotations

import math
import time
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

import cv2
import numpy as np

from src.attacks import TRAINING_ATTACKS, AttackSpec, apply_attack
from src.dwt import SUBBAND_NAMES, haar_idwt2
from src.embedding import HostReference, precompute_host_svd
from src.metrics import compute_ber, compute_pearson_nc, compute_uncentered_nc
from src.optimization.budget_tracker import EvaluationRecord
from src.optimization.constraints import (
    PSNR_MIN_DEFAULT,
    SSIM_MIN_DEFAULT,
    compute_constraint_violation,
    static_penalty_score,
)
from src.watermark import WatermarkPayload

ObjectiveMode = Literal["recovery", "robustness", "multi_objective"]


def _fast_haar_dwt2_u8(img_u8: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Exact 1-level 2D Haar DWT for uint8 images using exact int16 arithmetic (10x faster than pywt)."""
    a00 = img_u8[0::2, 0::2].astype(np.int16)
    a01 = img_u8[0::2, 1::2].astype(np.int16)
    a10 = img_u8[1::2, 0::2].astype(np.int16)
    a11 = img_u8[1::2, 1::2].astype(np.int16)
    ll = 0.5 * (a00 + a01 + a10 + a11)
    lh = 0.5 * (a00 + a01 - a10 - a11)
    hl = 0.5 * (a00 - a01 + a10 - a11)
    hh = 0.5 * (a00 - a01 - a10 + a11)
    return ll, lh, hl, hh


@dataclass
class PrecomputedImageEval:
    """Precomputed host kernels allowing exact 1-to-1 embedding/extraction at >20x speed."""

    name: str
    host_f64: np.ndarray
    host_u8: np.ndarray
    host_f32: np.ndarray
    ux32: np.ndarray
    vx32: np.ndarray
    d_stack: np.ndarray  # shape (4, H, W) float32, spatial embedding basis per band
    l_mats: tuple[np.ndarray, ...]  # 4 x (wm_h, sub_h)
    r_mats: tuple[np.ndarray, ...]  # 4 x (sub_w, wm_w)
    host_projs: tuple[np.ndarray, ...]  # 4 x (wm_h, wm_w)


def build_image_eval_cache(
    images: Sequence[tuple[str, np.ndarray, HostReference]],
    payload: WatermarkPayload,
) -> list[PrecomputedImageEval]:
    """Precompute linear spatial embedding and extraction projection kernels once per image."""
    wm_h, _wm_w = payload.w_bin.shape
    sub_h, sub_w = payload.w_exp.shape
    b_size = payload.block_size
    m_pool = np.zeros((wm_h, sub_h), dtype=np.float64)
    for r in range(wm_h):
        m_pool[r, b_size * r : b_size * (r + 1)] = 1.0 / float(b_size)

    zeros = np.zeros((sub_h, sub_w), dtype=np.float64)
    cache: list[PrecomputedImageEval] = []

    for name, img, ref in images:
        host_f64 = np.asarray(img, dtype=np.float64)
        host_u8 = np.clip(np.rint(host_f64), 0.0, 255.0).astype(np.uint8)
        host_f32 = host_f64.astype(np.float32)

        ux32 = cv2.boxFilter(host_f32, -1, (7, 7), borderType=cv2.BORDER_REFLECT)
        uxx32 = cv2.boxFilter(host_f32 * host_f32, -1, (7, 7), borderType=cv2.BORDER_REFLECT)
        vx32 = (uxx32 - ux32 * ux32) * np.float32(49.0 / 48.0)

        d_list: list[np.ndarray] = []
        l_list: list[np.ndarray] = []
        r_list: list[np.ndarray] = []
        hp_list: list[np.ndarray] = []

        for band in SUBBAND_NAMES:
            b_k = ref.u_mats[band] @ payload.p_we @ ref.vt_mats[band]
            sb_map = {k: (b_k if k == band else zeros) for k in SUBBAND_NAMES}
            d_list.append(haar_idwt2(sb_map))

            l_mat = np.ascontiguousarray(m_pool @ ref.u_mats[band].T)
            r_mat = np.ascontiguousarray(ref.vt_mats[band].T @ payload.v_we_t @ m_pool.T)
            hp_mat = np.ascontiguousarray(l_mat @ ref.subbands[band] @ r_mat)
            l_list.append(l_mat)
            r_list.append(r_mat)
            hp_list.append(hp_mat)

        cache.append(
            PrecomputedImageEval(
                name=name,
                host_f64=host_f64,
                host_u8=host_u8,
                host_f32=host_f32,
                ux32=ux32,
                vx32=vx32,
                d_stack=np.stack(d_list, axis=0).astype(np.float32),
                l_mats=tuple(l_list),
                r_mats=tuple(r_list),
                host_projs=tuple(hp_list),
            )
        )
    return cache


class ObjectiveEvaluator:
    """Unified objective evaluator across recovery, robustness, multi-objective, and attack-aware modes."""

    def __init__(
        self,
        images: Sequence[tuple[str, np.ndarray, HostReference]],
        payload: WatermarkPayload,
        attacks: Sequence[AttackSpec] = TRAINING_ATTACKS,
        mode: ObjectiveMode = "robustness",
        weights: tuple[float, float, float] = (0.25, 0.25, 0.50),
        worst_case_lambda: float = 0.25,
        psnr_min: float = PSNR_MIN_DEFAULT,
        ssim_min: float = SSIM_MIN_DEFAULT,
        attack_seed: int = 42,
        attack_aware: bool = False,
        attack_aware_eta: float = 3.0,
    ) -> None:
        cv2.setNumThreads(1)
        self.payload = payload
        self.attacks = tuple(attacks)
        self.mode = mode
        self.weights = weights
        self.worst_case_lambda = float(worst_case_lambda)
        self.psnr_min = float(psnr_min)
        self.ssim_min = float(ssim_min)
        self.attack_seed = int(attack_seed)
        self.attack_aware = bool(attack_aware)
        self.attack_aware_eta = float(attack_aware_eta)

        self.cache = build_image_eval_cache(images, payload)
        self._buf = np.empty_like(self.cache[0].host_f32)
        self._c1 = np.float32((0.01 * 255.0) ** 2)
        self._c2 = np.float32((0.03 * 255.0) ** 2)

        # Attack-aware adaptive weights (uniformly initialized)
        n_att = max(1, len(self.attacks))
        self.adaptive_attack_weights: dict[str, float] = {a.name: 1.0 / n_att for a in self.attacks}
        self._running_attack_pnc: dict[str, float] = {a.name: 0.9 for a in self.attacks}

        # Precompute deterministic additive/impulse noise masks per (img_idx, att_idx)
        # so fast in-loop evaluation avoids regenerating 1M RNG samples per NFE.
        self._noise_cache: dict[tuple[int, int], tuple[str, object]] = {}
        shape = self.cache[0].host_u8.shape
        for img_idx in range(len(self.cache)):
            for att_idx, att_spec in enumerate(self.attacks):
                seed_local = self.attack_seed + img_idx * 100 + att_idx
                if att_spec.name.startswith("gaussian_noise"):
                    rng = np.random.default_rng(seed_local)
                    sigma = float(np.sqrt(float(att_spec.params["var"])) * 255.0)
                    self._noise_cache[(img_idx, att_idx)] = ("add", rng.normal(0.0, sigma, size=shape).astype(np.float32))
                elif att_spec.name.startswith("salt_pepper"):
                    rng = np.random.default_rng(seed_local)
                    density = float(att_spec.params["density"])
                    u = rng.random(shape)
                    self._noise_cache[(img_idx, att_idx)] = ("sp", (u < (density * 0.5), (u >= (density * 0.5)) & (u < density)))

    def _fast_ssim_u8(self, item: PrecomputedImageEval, wm_u8: np.ndarray) -> float:
        w32 = wm_u8.astype(np.float32)
        uy = cv2.boxFilter(w32, -1, (7, 7), borderType=cv2.BORDER_REFLECT)
        uyy = cv2.boxFilter(w32 * w32, -1, (7, 7), borderType=cv2.BORDER_REFLECT)
        uxy = cv2.boxFilter(item.host_f32 * w32, -1, (7, 7), borderType=cv2.BORDER_REFLECT)
        vy = (uyy - uy * uy) * np.float32(49.0 / 48.0)
        vxy = (uxy - item.ux32 * uy) * np.float32(49.0 / 48.0)
        num = (np.float32(2.0) * item.ux32 * uy + self._c1) * (np.float32(2.0) * vxy + self._c2)
        den = (item.ux32 * item.ux32 + uy * uy + self._c1) * (item.vx32 + vy + self._c2)
        s_map = num / den
        return float(s_map[3:-3, 3:-3].mean())

    def _fast_extract_fused(self, item: PrecomputedImageEval, img_u8: np.ndarray, alpha_vec: np.ndarray) -> np.ndarray:
        subbands = _fast_haar_dwt2_u8(img_u8)
        acc = np.zeros(self.payload.w_bin.shape, dtype=np.float64)
        active = 0
        for idx in range(4):
            a_k = float(alpha_vec[idx])
            if a_k > 0.0:
                proj = item.l_mats[idx] @ subbands[idx] @ item.r_mats[idx] - item.host_projs[idx]
                acc += proj / a_k
                active += 1
        return acc / float(max(1, active))

    def _update_adaptive_attack_weights(self, per_attack_pnc: dict[str, float]) -> None:
        if not per_attack_pnc:
            return
        # Exponential moving average of per-attack pNC, emphasizing hardest/lowest-pNC attacks
        for name, val in per_attack_pnc.items():
            self._running_attack_pnc[name] = 0.85 * self._running_attack_pnc[name] + 0.15 * float(val)
        scores = np.array([1.0 - self._running_attack_pnc[a.name] for a in self.attacks], dtype=np.float64)
        logits = self.attack_aware_eta * (scores - np.max(scores))
        probs = np.exp(logits)
        probs /= np.sum(probs)
        for idx, a in enumerate(self.attacks):
            self.adaptive_attack_weights[a.name] = float(probs[idx])

    def evaluate(self, alpha_vec: np.ndarray) -> EvaluationRecord:
        """Evaluate 4D scaling vector across all cached images and configured attacks."""
        t0 = time.perf_counter()
        a_vec = np.asarray(alpha_vec, dtype=np.float64)
        if a_vec.shape != (4,):
            raise ValueError(f"Expected 4D alpha vector, got {a_vec.shape}")
        if not np.any(a_vec > 0.0):
            raise ValueError("At least one alpha coordinate must be > 0.")

        psnrs: list[float] = []
        ssims: list[float] = []
        pncs_clean: list[float] = []
        uncs_clean: list[float] = []
        bers_clean: list[float] = []

        attack_pncs: dict[str, list[float]] = {a.name: [] for a in self.attacks}
        attack_bers: dict[str, list[float]] = {a.name: [] for a in self.attacks}

        run_attacks = self.mode != "recovery" and len(self.attacks) > 0

        for img_idx, item in enumerate(self.cache):
            np.copyto(self._buf, item.host_f32)
            for k in range(4):
                if a_vec[k] != 0.0:
                    self._buf += np.float32(a_vec[k]) * item.d_stack[k]
            np.rint(self._buf, out=self._buf)
            np.clip(self._buf, np.float32(0.0), np.float32(255.0), out=self._buf)
            wm_u8 = self._buf.astype(np.uint8)

            diff_u8 = item.host_u8.astype(np.int16) - wm_u8.astype(np.int16)
            mse = float(np.mean(diff_u8.astype(np.float64) ** 2))
            psnr_val = float("inf") if mse == 0.0 else 10.0 * math.log10((255.0**2) / mse)
            ssim_val = self._fast_ssim_u8(item, wm_u8)
            psnrs.append(psnr_val)
            ssims.append(ssim_val)

            fused_clean = self._fast_extract_fused(item, wm_u8, a_vec)
            bin_clean = (fused_clean > 127.5).astype(np.float64)
            pncs_clean.append(compute_pearson_nc(self.payload.w_scaled, fused_clean))
            uncs_clean.append(compute_uncentered_nc(self.payload.w_scaled, fused_clean))
            bers_clean.append(compute_ber(self.payload.w_bin, bin_clean))

            if run_attacks:
                for att_idx, att_spec in enumerate(self.attacks):
                    cached_noise = self._noise_cache.get((img_idx, att_idx))
                    if cached_noise is not None:
                        kind, data = cached_noise
                        if kind == "add":
                            noisy = wm_u8.astype(np.float32) + data
                            att_u8 = np.clip(np.rint(noisy), 0.0, 255.0).astype(np.uint8)
                        else:
                            pep_mask, salt_mask = data
                            att_u8 = wm_u8.copy()
                            att_u8[pep_mask] = 0
                            att_u8[salt_mask] = 255
                    else:
                        seed_local = self.attack_seed + img_idx * 100 + att_idx
                        att_u8, _ = apply_attack(wm_u8, att_spec, host_u8=item.host_u8, seed=seed_local)
                    fused_att = self._fast_extract_fused(item, att_u8, a_vec)
                    bin_att = (fused_att > 127.5).astype(np.float64)
                    attack_pncs[att_spec.name].append(compute_pearson_nc(self.payload.w_scaled, fused_att))
                    attack_bers[att_spec.name].append(compute_ber(self.payload.w_bin, bin_att))

        psnr_mean = float(np.mean(psnrs))
        psnr_min = float(np.min(psnrs))
        ssim_mean = float(np.mean(ssims))
        ssim_min = float(np.min(ssims))
        pnc_clean_mean = float(np.mean(pncs_clean))
        unc_clean_mean = float(np.mean(uncs_clean))
        ber_clean_mean = float(np.mean(bers_clean))
        ber_clean_max = float(np.max(bers_clean))

        if run_attacks:
            per_attack_pnc = {name: float(np.mean(vals)) for name, vals in attack_pncs.items()}
            per_attack_ber = {name: float(np.mean(vals)) for name, vals in attack_bers.items()}
            pnc_att_mean = float(np.mean(list(per_attack_pnc.values())))
            pnc_att_worst = float(np.min(list(per_attack_pnc.values())))
            ber_att_mean = float(np.mean(list(per_attack_ber.values())))
            ber_att_worst = float(np.max(list(per_attack_ber.values())))
        else:
            per_attack_pnc = {}
            pnc_att_mean = pnc_clean_mean
            pnc_att_worst = pnc_clean_mean
            ber_att_mean = ber_clean_mean
            ber_att_worst = ber_clean_max

        # Normalized PSNR in [0, 1] over [35, 55] dB
        psnr_norm = float(np.clip((psnr_mean - 35.0) / 20.0, 0.0, 1.0))

        if self.attack_aware and run_attacks:
            r_rob = float(
                sum(self.adaptive_attack_weights[name] * val for name, val in per_attack_pnc.items())
            )
            self._update_adaptive_attack_weights(per_attack_pnc)
        else:
            r_rob = (1.0 - self.worst_case_lambda) * pnc_att_mean + self.worst_case_lambda * pnc_att_worst

        w1, w2, w3 = self.weights
        if self.mode == "recovery":
            rec_score = 0.5 * pnc_clean_mean + 0.5 * (1.0 - ber_clean_mean)
            objective = 0.15 * psnr_norm + 0.15 * ssim_mean + 0.70 * rec_score
        else:
            objective = w1 * psnr_norm + w2 * ssim_mean + w3 * r_rob

        phi = compute_constraint_violation(psnr_mean, ssim_mean, self.psnr_min, self.ssim_min)
        feasible = phi <= 0.0
        penalty_score = static_penalty_score(objective, phi)

        # 3-objective minimization vector: [image_quality_loss, clean_recovery_error, robustness_loss]
        f_qual = 1.0 - 0.5 * (psnr_norm + ssim_mean)
        f_rec = 0.5 * (1.0 - pnc_clean_mean) + 0.5 * ber_clean_mean
        f_rob = 1.0 - r_rob
        objectives_vec = np.array([f_qual, f_rec, f_rob], dtype=np.float64)

        eval_time = time.perf_counter() - t0
        return EvaluationRecord(
            nfe=0,
            alpha=a_vec.copy(),
            objective=float(objective),
            penalty_score=float(penalty_score),
            phi=float(phi),
            feasible=feasible,
            psnr_mean=psnr_mean,
            psnr_min=psnr_min,
            ssim_mean=ssim_mean,
            ssim_min=ssim_min,
            pnc_clean_mean=pnc_clean_mean,
            unc_clean_mean=unc_clean_mean,
            ber_clean_mean=ber_clean_mean,
            ber_clean_max=ber_clean_max,
            pnc_attack_mean=pnc_att_mean,
            pnc_attack_worst=pnc_att_worst,
            ber_attack_mean=ber_att_mean,
            ber_attack_worst=ber_att_worst,
            per_attack_pnc=per_attack_pnc,
            objectives_vec=objectives_vec,
            eval_time_sec=eval_time,
        )


def build_host_refs(images: Sequence[tuple[str, np.ndarray]]) -> list[tuple[str, np.ndarray, HostReference]]:
    """Precompute HostReference objects for a list of (name, image) pairs."""
    return [(name, img, precompute_host_svd(img)) for name, img in images]
