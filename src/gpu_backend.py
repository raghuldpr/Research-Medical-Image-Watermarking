"""GPU-aware PyTorch CUDA / CPU hybrid backend for medical image watermarking optimization.

Design principles:
- Keeps existing CPU NumPy/PyWavelets/OpenCV implementations as the exact reference.
- Accelerates repeated 1024x1024 embedding, PSNR, SSIM, 2D Haar DWT, projection extraction,
  and pure-tensor attacks (noise, salt-and-pepper, blur, median, resize, crop) in batched
  PyTorch tensors on CUDA when beneficial.
- Retains CPU OpenCV (`cv2.imencode` / `cv2.imdecode`) for JPEG compression to preserve exact
  standard libjpeg-turbo quantization semantics rather than approximating JPEG.
- Preserves uint8 round-half-to-even and [0, 255] clipping semantics.
"""

from __future__ import annotations

import math
import time
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from src.attacks import TRAINING_ATTACKS, AttackSpec, apply_attack
from src.embedding import HostReference
from src.optimization.budget_tracker import EvaluationRecord
from src.optimization.constraints import (
    PSNR_MIN_DEFAULT,
    SSIM_MIN_DEFAULT,
    compute_constraint_violation,
    static_penalty_score,
)
from src.optimization.objective import ObjectiveMode, build_image_eval_cache
from src.watermark import WatermarkPayload


def detect_torch_device(prefer_gpu: bool = True) -> torch.device:
    """Select CUDA device if requested and available, otherwise CPU."""
    if prefer_gpu and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def _pad_border_reflect_torch(x: torch.Tensor, pad: int) -> torch.Tensor:
    """Exact OpenCV BORDER_REFLECT (d c b a | a b c d) padding matching scipy/skimage SSIM."""
    if pad <= 0:
        return x
    # Pad height (dim=-2)
    top = torch.flip(x[..., :pad, :], dims=[-2])
    bot = torch.flip(x[..., -pad:, :], dims=[-2])
    xh = torch.cat([top, x, bot], dim=-2)
    # Pad width (dim=-1)
    left = torch.flip(xh[..., :, :pad], dims=[-1])
    right = torch.flip(xh[..., :, -pad:], dims=[-1])
    return torch.cat([left, xh, right], dim=-1)


def _pad_border_reflect101_torch(x: torch.Tensor, pad: int) -> torch.Tensor:
    """Exact OpenCV BORDER_REFLECT_101 (d c b | a | b c d) padding for GaussianBlur."""
    if pad <= 0:
        return x
    return F.pad(x, (pad, pad, pad, pad), mode="reflect")


def _gaussian_kernel_1d(ksize: int, sigma: float, device: torch.device) -> torch.Tensor:
    half = (ksize - 1) / 2.0
    coords = torch.arange(ksize, dtype=torch.float32, device=device) - half
    g = torch.exp(-(coords**2) / (2.0 * sigma * sigma))
    g /= torch.sum(g)
    return g


def batched_svd_torch(matrices: np.ndarray, device: torch.device | str = "cpu") -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute batched SVD on PyTorch CPU or CUDA and return NumPy (U, S, Vt)."""
    dev = torch.device(device)
    t = torch.as_tensor(matrices, dtype=torch.float64, device=dev)
    u, s, vt = torch.linalg.svd(t, full_matrices=False)
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    return u.cpu().numpy(), s.cpu().numpy(), vt.cpu().numpy()


class GpuObjectiveEvaluator:
    """Batched PyTorch GPU/Hybrid evaluator implementing the exact ObjectiveEvaluator contract."""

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
        device: torch.device | str | None = None,
    ) -> None:
        t_init0 = time.perf_counter()
        cv2.setNumThreads(1)
        self.device = torch.device(device) if device is not None else detect_torch_device(prefer_gpu=True)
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

        # Build CPU reference projections once, then move compact tensors to target device
        cpu_cache = build_image_eval_cache(images, payload)
        self.n_imgs = len(cpu_cache)
        self.img_shape = cpu_cache[0].host_u8.shape
        self.wm_shape = payload.w_bin.shape

        self.host_u8_cpu = [item.host_u8 for item in cpu_cache]
        host_f32_np = np.stack([item.host_f32 for item in cpu_cache], axis=0)  # (M, H, W)
        d_stack_np = np.stack([item.d_stack for item in cpu_cache], axis=0)  # (M, 4, H, W)

        self.host_f32 = torch.as_tensor(host_f32_np, dtype=torch.float32, device=self.device).unsqueeze(1)  # (M,1,H,W)
        self.d_stack = torch.as_tensor(d_stack_np, dtype=torch.float32, device=self.device)  # (M,4,H,W)

        # Precompute SSIM host moments on device
        self._c1 = (0.01 * 255.0) ** 2
        self._c2 = (0.03 * 255.0) ** 2
        self.ux = self._box_filter_7(self.host_f32)
        uxx = self._box_filter_7(self.host_f32 * self.host_f32)
        self.vx = (uxx - self.ux * self.ux) * (49.0 / 48.0)

        # Extraction projection matrices: shape (4, M, wm_h, sub_h) and (4, M, sub_w, wm_w)
        l_np = np.stack([[item.l_mats[b] for item in cpu_cache] for b in range(4)], axis=0)
        r_np = np.stack([[item.r_mats[b] for item in cpu_cache] for b in range(4)], axis=0)
        hp_np = np.stack([[item.host_projs[b] for item in cpu_cache] for b in range(4)], axis=0)
        self.l_mats = torch.as_tensor(l_np, dtype=torch.float32, device=self.device)  # (4, M, 64, 512)
        self.r_mats = torch.as_tensor(r_np, dtype=torch.float32, device=self.device)  # (4, M, 512, 64)
        self.host_projs = torch.as_tensor(hp_np, dtype=torch.float32, device=self.device)  # (4, M, 64, 64)

        # Watermark reference tensors for batched pNC & BER on device
        w_scaled_t = torch.as_tensor(payload.w_scaled, dtype=torch.float32, device=self.device)
        w_bin_t = torch.as_tensor(payload.w_bin > 0.5, dtype=torch.bool, device=self.device)
        self.w_bin_bool = w_bin_t
        w0 = w_scaled_t - torch.mean(w_scaled_t)
        self.w_zero_mean = w0
        self.w_zero_norm = torch.linalg.norm(w0)
        self.w_raw = w_scaled_t
        self.w_raw_norm = torch.linalg.norm(w_scaled_t)

        # Precompute deterministic attack caches on target device
        self._gpu_attack_cache: dict[tuple[int, int], tuple[str, object]] = {}
        h, w = self.img_shape
        for att_idx, att_spec in enumerate(self.attacks):
            name = att_spec.name
            p = att_spec.params
            if name.startswith("gaussian_noise"):
                sigma = float(np.sqrt(float(p["var"])) * 255.0)
                noises = [
                    np.random.default_rng(self.attack_seed + m * 100 + att_idx)
                    .normal(0.0, sigma, size=(h, w))
                    .astype(np.float32)
                    for m in range(self.n_imgs)
                ]
                self._gpu_attack_cache[(att_idx, 0)] = (
                    "add",
                    torch.as_tensor(np.stack(noises, axis=0), dtype=torch.float32, device=self.device).unsqueeze(1),
                )
            elif name.startswith("salt_pepper"):
                density = float(p["density"])
                peps, salts = [], []
                for m in range(self.n_imgs):
                    u = np.random.default_rng(self.attack_seed + m * 100 + att_idx).random((h, w))
                    peps.append(u < (density * 0.5))
                    salts.append((u >= (density * 0.5)) & (u < density))
                self._gpu_attack_cache[(att_idx, 0)] = (
                    "sp",
                    (
                        torch.as_tensor(np.stack(peps, axis=0), dtype=torch.bool, device=self.device).unsqueeze(1),
                        torch.as_tensor(np.stack(salts, axis=0), dtype=torch.bool, device=self.device).unsqueeze(1),
                    ),
                )
            elif name.startswith("gaussian_blur"):
                ksize = int(p["ksize"])
                sigma = float(p["sigma"])
                g1 = _gaussian_kernel_1d(ksize, sigma, self.device)
                g2 = torch.outer(g1, g1).view(1, 1, ksize, ksize)
                self._gpu_attack_cache[(att_idx, 0)] = ("gblur", (g2, ksize // 2))
            elif att_spec.family == "crop":
                # Deterministic mask matching src/attacks.py cropping_attack
                from src.attacks import cropping_attack

                ones = np.full((h, w), 255, dtype=np.uint8)
                mask_u8 = cropping_attack(ones, float(p["fraction"]), str(p["mode"]), fill_value=0)
                mask_t = torch.as_tensor((mask_u8 > 0).astype(np.float32), device=self.device).view(1, 1, h, w)
                self._gpu_attack_cache[(att_idx, 0)] = ("crop", mask_t)
            elif name.startswith("median"):
                self._gpu_attack_cache[(att_idx, 0)] = ("median", int(p["ksize"]))
            elif att_spec.family == "resize":
                self._gpu_attack_cache[(att_idx, 0)] = ("resize", (float(p["scale"]), str(p["interp"])))

        self._jpeg_pool = ThreadPoolExecutor(max_workers=min(4, max(1, self.n_imgs)))
        n_att = max(1, len(self.attacks))
        self.adaptive_attack_weights: dict[str, float] = {a.name: 1.0 / n_att for a in self.attacks}
        self._running_attack_pnc: dict[str, float] = {a.name: 0.9 for a in self.attacks}

        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        self.init_time_sec = time.perf_counter() - t_init0

    def close(self) -> None:
        self._jpeg_pool.shutdown(wait=False)

    def _box_filter_7(self, x: torch.Tensor) -> torch.Tensor:
        padded = _pad_border_reflect_torch(x, 3)
        return F.avg_pool2d(padded, kernel_size=7, stride=1)

    def _batched_ssim(self, wm_f32: torch.Tensor) -> torch.Tensor:
        uy = self._box_filter_7(wm_f32)
        uyy = self._box_filter_7(wm_f32 * wm_f32)
        uxy = self._box_filter_7(self.host_f32 * wm_f32)
        vy = (uyy - uy * uy) * (49.0 / 48.0)
        vxy = (uxy - self.ux * uy) * (49.0 / 48.0)
        num = (2.0 * self.ux * uy + self._c1) * (2.0 * vxy + self._c2)
        den = (self.ux * self.ux + uy * uy + self._c1) * (self.vx + vy + self._c2)
        s_map = num / den
        return torch.mean(s_map[..., 3:-3, 3:-3], dim=(1, 2, 3))

    def _apply_attack_batch(
        self,
        wm_f32: torch.Tensor,
        wm_u8_np: np.ndarray | None,
        att_idx: int,
        att_spec: AttackSpec,
    ) -> torch.Tensor:
        cached = self._gpu_attack_cache.get((att_idx, 0))
        if cached is not None:
            kind, data = cached
            if kind == "add":
                return torch.clamp(torch.round(wm_f32 + data), 0.0, 255.0)
            if kind == "sp":
                pep, salt = data
                out = torch.where(pep, torch.zeros_like(wm_f32), wm_f32)
                return torch.where(salt, torch.full_like(wm_f32, 255.0), out)
            if kind == "gblur":
                kernel, pad = data
                padded = _pad_border_reflect101_torch(wm_f32, pad)
                blurred = F.conv2d(padded, kernel)
                return torch.clamp(torch.round(blurred), 0.0, 255.0)
            if kind == "crop":
                return wm_f32 * data
            if kind == "median":
                k = int(data)
                pad = k // 2
                padded = F.pad(wm_f32, (pad, pad, pad, pad), mode="replicate")
                patches = padded.unfold(2, k, 1).unfold(3, k, 1)
                med = patches.contiguous().view(*wm_f32.shape, k * k).median(dim=-1).values
                return med
            if kind == "resize":
                scale, interp = data
                h, w = self.img_shape
                nh, nw = max(8, round(h * scale)), max(8, round(w * scale))
                mode = "bilinear" if interp == "bilinear" else "bicubic"
                down = F.interpolate(wm_f32, size=(nh, nw), mode=mode, align_corners=False)
                up = F.interpolate(down, size=(h, w), mode=mode, align_corners=False)
                return torch.clamp(torch.round(up), 0.0, 255.0)

        # Fallback (e.g. JPEG compression) executed accurately on CPU via OpenCV
        assert wm_u8_np is not None

        def _run_one(m: int) -> np.ndarray:
            att_u8, _ = apply_attack(
                wm_u8_np[m],
                att_spec,
                host_u8=self.host_u8_cpu[m],
                seed=self.attack_seed + m * 100 + att_idx,
            )
            return att_u8

        out_list = list(self._jpeg_pool.map(_run_one, range(self.n_imgs)))
        arr = np.stack(out_list, axis=0).astype(np.float32)
        return torch.as_tensor(arr, dtype=torch.float32, device=self.device).unsqueeze(1)

    def _batched_extract_metrics(
        self,
        imgs_f32: torch.Tensor,  # shape (A, M, H, W)
        alpha_vec: np.ndarray,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute batched (pNC, uNC, BER) of shape (A, M) across all A variants and M images."""
        a_cnt, m_cnt, _, _ = imgs_f32.shape
        a00 = imgs_f32[..., 0::2, 0::2]
        a01 = imgs_f32[..., 0::2, 1::2]
        a10 = imgs_f32[..., 1::2, 0::2]
        a11 = imgs_f32[..., 1::2, 1::2]
        subbands = (
            0.5 * (a00 + a01 + a10 + a11),
            0.5 * (a00 + a01 - a10 - a11),
            0.5 * (a00 - a01 + a10 - a11),
            0.5 * (a00 - a01 - a10 + a11),
        )

        acc = torch.zeros((a_cnt, m_cnt, *self.wm_shape), dtype=torch.float32, device=self.device)
        active = 0
        for b_idx in range(4):
            a_k = float(alpha_vec[b_idx])
            if a_k > 0.0:
                # l_mats[b_idx]: (M, 64, 512), subbands[b_idx]: (A, M, 512, 512), r_mats[b_idx]: (M, 512, 64)
                proj = torch.einsum("mih,amhw,mwj->amij", self.l_mats[b_idx], subbands[b_idx], self.r_mats[b_idx])
                acc = acc + (proj - self.host_projs[b_idx].unsqueeze(0)) / a_k
                active += 1
        fused = acc / float(max(1, active))

        # Batched Pearson NC, uncentered NC, and BER
        fused_zero = fused - torch.mean(fused, dim=(-2, -1), keepdim=True)
        num_p = torch.sum(fused_zero * self.w_zero_mean, dim=(-2, -1))
        den_p = torch.linalg.norm(fused_zero.flatten(-2), dim=-1) * self.w_zero_norm
        pnc = torch.where(den_p > 0.0, num_p / den_p, torch.zeros_like(num_p))

        num_u = torch.sum(fused * self.w_raw, dim=(-2, -1))
        den_u = torch.linalg.norm(fused.flatten(-2), dim=-1) * self.w_raw_norm
        unc = torch.where(den_u > 0.0, num_u / den_u, torch.zeros_like(num_u))

        ext_bin = fused > 127.5
        ber = torch.mean((ext_bin != self.w_bin_bool).to(torch.float32), dim=(-2, -1))
        return pnc, unc, ber

    @torch.inference_mode()
    def evaluate(self, alpha_vec: np.ndarray) -> EvaluationRecord:
        """Evaluate 4D alpha candidate on configured device matching ObjectiveEvaluator."""
        t0 = time.perf_counter()
        a_vec = np.asarray(alpha_vec, dtype=np.float64)
        if a_vec.shape != (4,):
            raise ValueError(f"Expected 4D alpha vector, got {a_vec.shape}")
        if not np.any(a_vec > 0.0):
            raise ValueError("At least one alpha coordinate must be > 0.")

        a_t = torch.as_tensor(a_vec, dtype=torch.float32, device=self.device).view(1, 4, 1, 1)
        wm_float = self.host_f32 + torch.sum(a_t * self.d_stack, dim=1, keepdim=True)
        wm_u8_f = torch.clamp(torch.round(wm_float), 0.0, 255.0)

        mse_vec = torch.mean((self.host_f32 - wm_u8_f) ** 2, dim=(1, 2, 3))
        psnrs = [
            float("inf") if float(m) == 0.0 else 10.0 * math.log10((255.0**2) / float(m))
            for m in mse_vec.detach().cpu().tolist()
        ]
        ssim_vec = self._batched_ssim(wm_u8_f)
        ssims = [float(v) for v in ssim_vec.detach().cpu().tolist()]

        run_attacks = self.mode != "recovery" and len(self.attacks) > 0
        variants = [wm_u8_f.squeeze(1)]  # clean first -> (M, H, W)

        if run_attacks:
            needs_cpu_u8 = any((att_idx, 0) not in self._gpu_attack_cache for att_idx in range(len(self.attacks)))
            wm_u8_np = wm_u8_f.squeeze(1).to(torch.uint8).cpu().numpy() if needs_cpu_u8 else None
            for att_idx, att_spec in enumerate(self.attacks):
                att_t = self._apply_attack_batch(wm_u8_f, wm_u8_np, att_idx, att_spec)
                variants.append(att_t.squeeze(1))

        stacked = torch.stack(variants, dim=0)  # (1 + K, M, H, W)
        pnc_mat, unc_mat, ber_mat = self._batched_extract_metrics(stacked, a_vec)
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)

        pnc_np = pnc_mat.cpu().numpy()
        unc_np = unc_mat.cpu().numpy()
        ber_np = ber_mat.cpu().numpy()

        psnr_mean = float(np.mean(psnrs))
        psnr_min = float(np.min(psnrs))
        ssim_mean = float(np.mean(ssims))
        ssim_min = float(np.min(ssims))
        pnc_clean_mean = float(np.mean(pnc_np[0]))
        unc_clean_mean = float(np.mean(unc_np[0]))
        ber_clean_mean = float(np.mean(ber_np[0]))
        ber_clean_max = float(np.max(ber_np[0]))

        if run_attacks:
            per_attack_pnc = {att.name: float(np.mean(pnc_np[1 + idx])) for idx, att in enumerate(self.attacks)}
            per_attack_ber = {att.name: float(np.mean(ber_np[1 + idx])) for idx, att in enumerate(self.attacks)}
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

        psnr_norm = float(np.clip((psnr_mean - 35.0) / 20.0, 0.0, 1.0))

        if self.attack_aware and run_attacks:
            r_rob = float(sum(self.adaptive_attack_weights[n] * v for n, v in per_attack_pnc.items()))
            for name, val in per_attack_pnc.items():
                self._running_attack_pnc[name] = 0.85 * self._running_attack_pnc[name] + 0.15 * float(val)
            scores = np.array([1.0 - self._running_attack_pnc[a.name] for a in self.attacks], dtype=np.float64)
            probs = np.exp(self.attack_aware_eta * (scores - np.max(scores)))
            probs /= np.sum(probs)
            for idx, a in enumerate(self.attacks):
                self.adaptive_attack_weights[a.name] = float(probs[idx])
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
