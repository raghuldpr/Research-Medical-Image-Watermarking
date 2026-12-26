"""Reusable image attack and geometric registration framework for watermarking evaluation.

Attacks are strictly partitioned into:
- TRAINING_ATTACKS (used inside optimization objective)
- VALIDATION_ATTACKS (held-out validation attacks for tuning/ablation checks)
- TEST_ATTACKS (unseen final test attacks, never leaked into optimization)
- GEOMETRIC_TEST_ATTACKS (unseen rotation/translation attacks paired with registration)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import cv2
import numpy as np
from scipy.signal import wiener as scipy_wiener

AttackSplit = Literal["train", "val", "test", "geometric", "curve", "combined"]


@dataclass(frozen=True)
class AttackSpec:
    """Deterministic specification of a single image distortion operator."""

    name: str
    family: str
    split: AttackSplit
    params: dict[str, object]
    requires_registration: bool = False


TRAINING_ATTACKS: tuple[AttackSpec, ...] = (
    AttackSpec("jpeg_qf70", "jpeg", "train", {"quality": 70}),
    AttackSpec("jpeg_qf50", "jpeg", "train", {"quality": 50}),
    AttackSpec("gaussian_noise_002", "noise", "train", {"var": 0.002}),
    AttackSpec("salt_pepper_01", "noise", "train", {"density": 0.01}),
    AttackSpec("median_3x3", "filter", "train", {"ksize": 3}),
    AttackSpec("gaussian_blur_08", "filter", "train", {"sigma": 0.8, "ksize": 5}),
    AttackSpec("resize_050", "resize", "train", {"scale": 0.5, "interp": "bilinear"}),
    AttackSpec("crop_center_10", "crop", "train", {"fraction": 0.10, "mode": "center"}),
)

VALIDATION_ATTACKS: tuple[AttackSpec, ...] = (
    AttackSpec("jpeg_qf60", "jpeg", "val", {"quality": 60}),
    AttackSpec("gaussian_noise_003", "noise", "val", {"var": 0.003}),
    AttackSpec("salt_pepper_02", "noise", "val", {"density": 0.02}),
    AttackSpec("gaussian_blur_12", "filter", "val", {"sigma": 1.2, "ksize": 5}),
    AttackSpec("resize_075", "resize", "val", {"scale": 0.75, "interp": "bicubic"}),
    AttackSpec("crop_border_15", "crop", "val", {"fraction": 0.15, "mode": "border"}),
)

TEST_ATTACKS: tuple[AttackSpec, ...] = (
    AttackSpec("jpeg_qf85", "jpeg", "test", {"quality": 85}),
    AttackSpec("jpeg_qf30", "jpeg", "test", {"quality": 30}),
    AttackSpec("gaussian_noise_005", "noise", "test", {"var": 0.005}),
    AttackSpec("salt_pepper_03", "noise", "test", {"density": 0.03}),
    AttackSpec("speckle_005", "noise", "test", {"var": 0.005}),
    AttackSpec("median_5x5", "filter", "test", {"ksize": 5}),
    AttackSpec("mean_3x3", "filter", "test", {"ksize": 3}),
    AttackSpec("wiener_3x3", "filter", "test", {"mysize": 3}),
    AttackSpec("resize_025", "resize", "test", {"scale": 0.25, "interp": "bicubic"}),
    AttackSpec("crop_corner_20", "crop", "test", {"fraction": 0.20, "mode": "corner"}),
    AttackSpec("gamma_12", "contrast", "test", {"gamma": 1.2}),
    AttackSpec("clahe_20", "contrast", "test", {"clip_limit": 2.0, "tile_size": 8}),
)

GEOMETRIC_TEST_ATTACKS: tuple[AttackSpec, ...] = (
    AttackSpec("rotate_pos2", "geometric", "geometric", {"angle_deg": 2.0}, requires_registration=True),
    AttackSpec("rotate_neg5", "geometric", "geometric", {"angle_deg": -5.0}, requires_registration=True),
    AttackSpec("translate_5_5", "geometric", "geometric", {"dx": 5.0, "dy": 5.0}, requires_registration=True),
    AttackSpec("translate_neg8_4", "geometric", "geometric", {"dx": -8.0, "dy": 4.0}, requires_registration=True),
)

FINAL_CURVE_ATTACKS: tuple[AttackSpec, ...] = (
    # JPEG compression strength curve
    AttackSpec("curve_jpeg_qf90", "jpeg", "curve", {"quality": 90}),
    AttackSpec("curve_jpeg_qf70", "jpeg", "curve", {"quality": 70}),
    AttackSpec("curve_jpeg_qf50", "jpeg", "curve", {"quality": 50}),
    AttackSpec("curve_jpeg_qf30", "jpeg", "curve", {"quality": 30}),
    AttackSpec("curve_jpeg_qf15", "jpeg", "curve", {"quality": 15}),
    # Additive Gaussian noise strength curve
    AttackSpec("curve_gnoise_0005", "noise", "curve", {"var": 0.0005}),
    AttackSpec("curve_gnoise_002", "noise", "curve", {"var": 0.002}),
    AttackSpec("curve_gnoise_005", "noise", "curve", {"var": 0.005}),
    AttackSpec("curve_gnoise_010", "noise", "curve", {"var": 0.010}),
    AttackSpec("curve_gnoise_020", "noise", "curve", {"var": 0.020}),
    # Gaussian low-pass blur strength curve
    AttackSpec("curve_gblur_04", "filter", "curve", {"sigma": 0.4, "ksize": 5}),
    AttackSpec("curve_gblur_08", "filter", "curve", {"sigma": 0.8, "ksize": 5}),
    AttackSpec("curve_gblur_12", "filter", "curve", {"sigma": 1.2, "ksize": 5}),
    AttackSpec("curve_gblur_16", "filter", "curve", {"sigma": 1.6, "ksize": 7}),
    AttackSpec("curve_gblur_20", "filter", "curve", {"sigma": 2.0, "ksize": 9}),
    # Center cropping strength curve
    AttackSpec("curve_crop_05", "crop", "curve", {"fraction": 0.05, "mode": "center"}),
    AttackSpec("curve_crop_10", "crop", "curve", {"fraction": 0.10, "mode": "center"}),
    AttackSpec("curve_crop_15", "crop", "curve", {"fraction": 0.15, "mode": "center"}),
    AttackSpec("curve_crop_20", "crop", "curve", {"fraction": 0.20, "mode": "center"}),
    AttackSpec("curve_crop_30", "crop", "curve", {"fraction": 0.30, "mode": "center"}),
    # Bilinear down/up resizing strength curve
    AttackSpec("curve_resize_90", "resize", "curve", {"scale": 0.90, "interp": "bilinear"}),
    AttackSpec("curve_resize_75", "resize", "curve", {"scale": 0.75, "interp": "bilinear"}),
    AttackSpec("curve_resize_50", "resize", "curve", {"scale": 0.50, "interp": "bilinear"}),
    AttackSpec("curve_resize_35", "resize", "curve", {"scale": 0.35, "interp": "bilinear"}),
    AttackSpec("curve_resize_25", "resize", "curve", {"scale": 0.25, "interp": "bilinear"}),
)

FINAL_COMBINED_ATTACKS: tuple[AttackSpec, ...] = (
    AttackSpec("comb_jpeg50_gnoise002", "compound", "combined", {"steps": ("curve_jpeg_qf50", "curve_gnoise_002")}),
    AttackSpec("comb_gblur08_jpeg50", "compound", "combined", {"steps": ("curve_gblur_08", "curve_jpeg_qf50")}),
    AttackSpec("comb_resize50_jpeg50", "compound", "combined", {"steps": ("curve_resize_50", "curve_jpeg_qf50")}),
    AttackSpec("comb_crop10_jpeg50", "compound", "combined", {"steps": ("curve_crop_10", "curve_jpeg_qf50")}),
    AttackSpec("comb_resize50_gnoise002", "compound", "combined", {"steps": ("curve_resize_50", "curve_gnoise_002")}),
)

ALL_ATTACKS_BY_NAME: dict[str, AttackSpec] = {
    spec.name: spec
    for spec in (
        *TRAINING_ATTACKS,
        *VALIDATION_ATTACKS,
        *TEST_ATTACKS,
        *GEOMETRIC_TEST_ATTACKS,
        *FINAL_CURVE_ATTACKS,
        *FINAL_COMBINED_ATTACKS,
    )
}


def _ensure_uint8(image: np.ndarray) -> np.ndarray:
    arr = np.asarray(image)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D grayscale image, got shape {arr.shape}")
    if arr.dtype == np.uint8:
        return arr
    return np.clip(np.rint(arr), 0.0, 255.0).astype(np.uint8)


def jpeg_compression(image_u8: np.ndarray, quality: int) -> np.ndarray:
    """Apply lossy JPEG compression and decode back to grayscale uint8."""
    img = _ensure_uint8(image_u8)
    q = int(np.clip(quality, 1, 100))
    ok, encoded = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), q])
    if not ok:
        raise RuntimeError(f"OpenCV JPEG encoding failed at quality={q}")
    decoded = cv2.imdecode(encoded, cv2.IMREAD_GRAYSCALE)
    if decoded is None:
        raise RuntimeError("OpenCV JPEG decoding returned None")
    return decoded


def gaussian_noise(image_u8: np.ndarray, var: float, seed: int = 0) -> np.ndarray:
    """Add zero-mean Gaussian noise with normalized [0, 1] variance `var`."""
    img = _ensure_uint8(image_u8)
    if var < 0.0:
        raise ValueError(f"Noise variance must be >= 0, got {var}")
    rng = np.random.default_rng(seed)
    sigma = float(np.sqrt(var) * 255.0)
    noisy = img.astype(np.float64) + rng.normal(0.0, sigma, size=img.shape)
    return np.clip(np.rint(noisy), 0.0, 255.0).astype(np.uint8)


def salt_and_pepper_noise(image_u8: np.ndarray, density: float, seed: int = 0) -> np.ndarray:
    """Apply salt (255) and pepper (0) impulse noise of total density `density`."""
    img = _ensure_uint8(image_u8)
    if not (0.0 <= density <= 1.0):
        raise ValueError(f"Salt-and-pepper density must be in [0, 1], got {density}")
    rng = np.random.default_rng(seed)
    out = img.copy()
    u = rng.random(img.shape)
    out[u < (density * 0.5)] = 0
    out[(u >= (density * 0.5)) & (u < density)] = 255
    return out


def speckle_noise(image_u8: np.ndarray, var: float, seed: int = 0) -> np.ndarray:
    """Apply multiplicative speckle noise I + I * N(0, var)."""
    img = _ensure_uint8(image_u8)
    if var < 0.0:
        raise ValueError(f"Speckle variance must be >= 0, got {var}")
    rng = np.random.default_rng(seed)
    sigma = float(np.sqrt(var))
    f = img.astype(np.float64)
    noisy = f + f * rng.normal(0.0, sigma, size=img.shape)
    return np.clip(np.rint(noisy), 0.0, 255.0).astype(np.uint8)


def gaussian_filter(image_u8: np.ndarray, sigma: float = 0.8, ksize: int = 5) -> np.ndarray:
    """Apply 2D Gaussian low-pass smoothing."""
    img = _ensure_uint8(image_u8)
    k = int(ksize)
    if k <= 0 or k % 2 == 0:
        raise ValueError(f"Kernel size must be positive odd integer, got {k}")
    return cv2.GaussianBlur(img, (k, k), sigmaX=float(sigma), sigmaY=float(sigma))


def median_filter(image_u8: np.ndarray, ksize: int = 3) -> np.ndarray:
    """Apply 2D median filter."""
    img = _ensure_uint8(image_u8)
    k = int(ksize)
    if k <= 0 or k % 2 == 0:
        raise ValueError(f"Kernel size must be positive odd integer, got {k}")
    return cv2.medianBlur(img, k)


def mean_filter(image_u8: np.ndarray, ksize: int = 3) -> np.ndarray:
    """Apply 2D box/mean filter."""
    img = _ensure_uint8(image_u8)
    k = int(ksize)
    if k <= 0:
        raise ValueError(f"Kernel size must be positive, got {k}")
    return cv2.blur(img, (k, k))


def wiener_filter(image_u8: np.ndarray, mysize: int = 3) -> np.ndarray:
    """Apply adaptive 2D Wiener filter."""
    img = _ensure_uint8(image_u8)
    f = img.astype(np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        filtered = scipy_wiener(f, mysize=int(mysize))
    # Replace NaNs if local variance is zero in flat regions
    filtered = np.where(np.isfinite(filtered), filtered, f)
    return np.clip(np.rint(filtered), 0.0, 255.0).astype(np.uint8)


def resizing_attack(image_u8: np.ndarray, scale: float = 0.5, interp: str = "bilinear") -> np.ndarray:
    """Downscale by `scale` and upscale back to original dimensions."""
    img = _ensure_uint8(image_u8)
    if not (0.0 < scale <= 1.0):
        raise ValueError(f"Scale must be in (0, 1], got {scale}")
    interp_flag = cv2.INTER_LINEAR if interp == "bilinear" else cv2.INTER_CUBIC
    h, w = img.shape
    nh, nw = max(8, round(h * scale)), max(8, round(w * scale))
    down = cv2.resize(img, (nw, nh), interpolation=interp_flag)
    up = cv2.resize(down, (w, h), interpolation=interp_flag)
    return _ensure_uint8(up)


def cropping_attack(
    image_u8: np.ndarray,
    fraction: float = 0.10,
    mode: str = "center",
    fill_value: int = 0,
) -> np.ndarray:
    """Mask an area fraction of the image in-place to `fill_value` while preserving frame size."""
    img = _ensure_uint8(image_u8)
    if not (0.0 <= fraction < 1.0):
        raise ValueError(f"Crop fraction must be in [0, 1), got {fraction}")
    out = img.copy()
    if fraction == 0.0:
        return out
    h, w = out.shape
    if mode == "center":
        side_scale = float(np.sqrt(fraction))
        ch = max(1, round(h * side_scale))
        cw = max(1, round(w * side_scale))
        r0 = (h - ch) // 2
        c0 = (w - cw) // 2
        out[r0 : r0 + ch, c0 : c0 + cw] = fill_value
    elif mode == "corner":
        side_scale = float(np.sqrt(fraction))
        ch = max(1, round(h * side_scale))
        cw = max(1, round(w * side_scale))
        out[:ch, :cw] = fill_value
    elif mode == "border":
        # Remove outer frame totaling ~fraction of pixels
        keep_scale = float(np.sqrt(1.0 - fraction))
        kh = max(1, round(h * keep_scale))
        kw = max(1, round(w * keep_scale))
        r0 = (h - kh) // 2
        c0 = (w - kw) // 2
        masked = np.full_like(out, fill_value)
        masked[r0 : r0 + kh, c0 : c0 + kw] = out[r0 : r0 + kh, c0 : c0 + kw]
        out = masked
    else:
        raise ValueError(f"Unknown crop mode: {mode}")
    return out


def gamma_correction(image_u8: np.ndarray, gamma: float = 1.2) -> np.ndarray:
    """Apply power-law gamma intensity transform."""
    img = _ensure_uint8(image_u8)
    if gamma <= 0.0:
        raise ValueError(f"Gamma must be > 0, got {gamma}")
    normed = img.astype(np.float64) / 255.0
    corrected = (normed ** float(gamma)) * 255.0
    return np.clip(np.rint(corrected), 0.0, 255.0).astype(np.uint8)


def clahe_attack(image_u8: np.ndarray, clip_limit: float = 2.0, tile_size: int = 8) -> np.ndarray:
    """Apply Contrast Limited Adaptive Histogram Equalization (CLAHE)."""
    img = _ensure_uint8(image_u8)
    clahe = cv2.createCLAHE(clipLimit=float(clip_limit), tileGridSize=(int(tile_size), int(tile_size)))
    return clahe.apply(img)


def rotate_attack(image_u8: np.ndarray, angle_deg: float) -> np.ndarray:
    """Rotate image around its center by `angle_deg` degrees."""
    img = _ensure_uint8(image_u8)
    h, w = img.shape
    mat = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), float(angle_deg), 1.0)
    return cv2.warpAffine(
        img,
        mat,
        (w, h),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REFLECT_101,
    )


def translate_attack(image_u8: np.ndarray, dx: float, dy: float) -> np.ndarray:
    """Translate image by (dx, dy) pixels."""
    img = _ensure_uint8(image_u8)
    h, w = img.shape
    mat = np.float32([[1.0, 0.0, float(dx)], [0.0, 1.0, float(dy)]])
    return cv2.warpAffine(
        img,
        mat,
        (w, h),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REFLECT_101,
    )


def register_to_host(attacked_u8: np.ndarray, host_u8: np.ndarray) -> tuple[np.ndarray, dict[str, object]]:
    """Align a geometrically transformed suspect image back to the host frame before non-blind extraction.

    Uses multi-scale Enhanced Correlation Coefficient (ECC) Euclidean registration on a 256x256
    smoothed proxy (fast and sub-pixel accurate), with ORB + RANSAC affine fallback.
    """
    suspect = _ensure_uint8(attacked_u8)
    host = _ensure_uint8(host_u8)
    if suspect.shape != host.shape:
        suspect = cv2.resize(suspect, (host.shape[1], host.shape[0]), interpolation=cv2.INTER_CUBIC)

    h, w = host.shape
    scale_ds = 256.0 / float(max(h, w))
    dw, dh = max(32, round(w * scale_ds)), max(32, round(h * scale_ds))
    host_ds = cv2.GaussianBlur(cv2.resize(host, (dw, dh), interpolation=cv2.INTER_AREA), (5, 5), 1.0)
    susp_ds = cv2.GaussianBlur(cv2.resize(suspect, (dw, dh), interpolation=cv2.INTER_AREA), (5, 5), 1.0)

    warp_matrix = np.eye(2, 3, dtype=np.float32)
    criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 150, 1e-6)
    method_used = "ecc_euclidean"
    converged = False
    cc = 0.0

    try:
        cc, warp_ds = cv2.findTransformECC(
            host_ds.astype(np.float32),
            susp_ds.astype(np.float32),
            warp_matrix,
            cv2.MOTION_EUCLIDEAN,
            criteria,
        )
        warp_full = warp_ds.copy()
        warp_full[0, 2] *= float(w) / float(dw)
        warp_full[1, 2] *= float(h) / float(dh)
        aligned = cv2.warpAffine(
            suspect,
            warp_full,
            (w, h),
            flags=cv2.INTER_CUBIC + cv2.WARP_INVERSE_MAP,
            borderMode=cv2.BORDER_REFLECT_101,
        )
        converged = True
    except cv2.error:
        # Fallback to ORB + RANSAC partial affine registration
        method_used = "orb_ransac_fallback"
        orb = cv2.ORB_create(nfeatures=1000)
        kp1, des1 = orb.detectAndCompute(suspect, None)
        kp2, des2 = orb.detectAndCompute(host, None)
        if des1 is not None and des2 is not None and len(kp1) >= 8 and len(kp2) >= 8:
            matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
            matches = sorted(matcher.match(des1, des2), key=lambda m: m.distance)[:150]
            if len(matches) >= 6:
                src_pts = np.float32([kp1[m.queryIdx].pt for m in matches]).reshape(-1, 1, 2)
                dst_pts = np.float32([kp2[m.trainIdx].pt for m in matches]).reshape(-1, 1, 2)
                mat, inliers = cv2.estimateAffinePartial2D(src_pts, dst_pts, method=cv2.RANSAC)
                if mat is not None:
                    aligned = cv2.warpAffine(
                        suspect,
                        mat,
                        (w, h),
                        flags=cv2.INTER_CUBIC,
                        borderMode=cv2.BORDER_REFLECT_101,
                    )
                    converged = True
                    cc = float(np.mean(inliers)) if inliers is not None else 0.0
                else:
                    aligned = suspect.copy()
            else:
                aligned = suspect.copy()
        else:
            aligned = suspect.copy()

    # Interior RMSE (ignoring 16px border where reflection/extrapolation occurs)
    margin = min(16, h // 8, w // 8)
    interior_diff = aligned[margin : h - margin, margin : w - margin].astype(np.float64) - host[
        margin : h - margin, margin : w - margin
    ].astype(np.float64)
    reg_rmse = float(np.sqrt(np.mean(interior_diff**2)))

    return aligned, {
        "method": method_used,
        "converged": converged,
        "ecc_or_inlier_score": float(cc),
        "registration_interior_rmse": reg_rmse,
    }


def apply_attack(
    image_u8: np.ndarray,
    spec: AttackSpec | str,
    host_u8: np.ndarray | None = None,
    seed: int = 0,
    register_geometric: bool = True,
) -> tuple[np.ndarray, dict[str, object]]:
    """Apply an AttackSpec by object or name, optionally registering geometric attacks to `host_u8`."""
    attack = ALL_ATTACKS_BY_NAME[spec] if isinstance(spec, str) else spec
    p = attack.params
    name = attack.name

    if attack.family == "compound":
        steps = tuple(p["steps"])  # type: ignore[arg-type]
        cur = _ensure_uint8(image_u8)
        step_metas: list[dict[str, object]] = []
        for idx, step_spec in enumerate(steps):
            cur, step_meta = apply_attack(
                cur,
                step_spec,
                host_u8=host_u8,
                seed=seed + idx,
                register_geometric=register_geometric,
            )
            step_metas.append(step_meta)
        return cur, {
            "attack_name": attack.name,
            "family": attack.family,
            "split": attack.split,
            "steps": step_metas,
        }
    if attack.family == "jpeg":
        distorted = jpeg_compression(image_u8, int(p["quality"]))
    elif name.startswith(("gaussian_noise", "curve_gnoise")):
        distorted = gaussian_noise(image_u8, float(p["var"]), seed=seed)
    elif name.startswith("salt_pepper"):
        distorted = salt_and_pepper_noise(image_u8, float(p["density"]), seed=seed)
    elif name.startswith("speckle"):
        distorted = speckle_noise(image_u8, float(p["var"]), seed=seed)
    elif name.startswith("median"):
        distorted = median_filter(image_u8, int(p["ksize"]))
    elif name.startswith(("gaussian_blur", "curve_gblur")):
        distorted = gaussian_filter(image_u8, float(p["sigma"]), int(p["ksize"]))
    elif name.startswith("mean"):
        distorted = mean_filter(image_u8, int(p["ksize"]))
    elif name.startswith("wiener"):
        distorted = wiener_filter(image_u8, int(p["mysize"]))
    elif attack.family == "resize":
        distorted = resizing_attack(image_u8, float(p["scale"]), str(p["interp"]))
    elif attack.family == "crop":
        distorted = cropping_attack(image_u8, float(p["fraction"]), str(p["mode"]))
    elif name.startswith("gamma"):
        distorted = gamma_correction(image_u8, float(p["gamma"]))
    elif name.startswith("clahe"):
        distorted = clahe_attack(image_u8, float(p["clip_limit"]), int(p["tile_size"]))
    elif name.startswith("rotate"):
        distorted = rotate_attack(image_u8, float(p["angle_deg"]))
    elif name.startswith("translate"):
        distorted = translate_attack(image_u8, float(p["dx"]), float(p["dy"]))
    else:
        raise ValueError(f"Unsupported attack specification: {attack}")

    meta: dict[str, object] = {"attack_name": attack.name, "family": attack.family, "split": attack.split}
    if attack.requires_registration and register_geometric:
        if host_u8 is None:
            raise ValueError(f"Geometric attack '{attack.name}' requires host_u8 for registration.")
        aligned, reg_info = register_to_host(distorted, host_u8)
        meta["registration"] = reg_info
        return aligned, meta

    return distorted, meta
