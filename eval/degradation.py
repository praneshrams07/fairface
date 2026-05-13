"""Synthetic CCTV-style image degradation (CPU, PIL/numpy only)."""
from __future__ import annotations

import io
from dataclasses import dataclass
from typing import Any

import numpy as np
from PIL import Image, ImageFilter, ImageOps


@dataclass
class DegradationConfig:
    """All effects optional; defaults leave image unchanged."""

    name: str = "baseline"
    # Downscale shortest side to this many pixels, then upscale back to original size (simulates cheap sensor + upscale)
    downscale_min_side: int | None = None
    gaussian_blur_radius: float = 0.0
    jpeg_quality: int | None = None  # None = skip recompression
    low_light_factor: float = 1.0  # multiply RGB in [0,255]; <1 darkens
    gaussian_noise_std: float = 0.0  # additive noise std on float [0,1] image
    grayscale: bool = False
    seed: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return {k: getattr(self, k) for k in self.__dataclass_fields__}


def _pil_to_float01(im: Image.Image) -> np.ndarray:
    arr = np.asarray(im.convert("RGB"), dtype=np.float32) / 255.0
    return np.clip(arr, 0.0, 1.0)


def _float01_to_pil(arr: np.ndarray) -> Image.Image:
    out = (np.clip(arr, 0.0, 1.0) * 255.0).round().astype(np.uint8)
    return Image.fromarray(out, mode="RGB")


def apply_degradation(image: Image.Image, cfg: DegradationConfig) -> Image.Image:
    """Return a new RGB PIL image with degradation applied."""
    rng = np.random.default_rng(cfg.seed)
    im = image.convert("RGB")
    w, h = im.size

    if cfg.downscale_min_side is not None and cfg.downscale_min_side > 0:
        m = min(w, h)
        if m > cfg.downscale_min_side:
            scale = cfg.downscale_min_side / float(m)
            nw, nh = max(1, int(w * scale)), max(1, int(h * scale))
            im = im.resize((nw, nh), Image.Resampling.BOX)
            im = im.resize((w, h), Image.Resampling.BICUBIC)

    if cfg.grayscale:
        im = ImageOps.grayscale(im).convert("RGB")

    arr = _pil_to_float01(im)

    if cfg.low_light_factor != 1.0:
        arr = np.clip(arr * float(cfg.low_light_factor), 0.0, 1.0)

    if cfg.gaussian_noise_std > 0:
        noise = rng.normal(0.0, cfg.gaussian_noise_std, arr.shape).astype(np.float32)
        arr = np.clip(arr + noise, 0.0, 1.0)

    im = _float01_to_pil(arr)

    if cfg.gaussian_blur_radius and cfg.gaussian_blur_radius > 0:
        im = im.filter(ImageFilter.GaussianBlur(radius=float(cfg.gaussian_blur_radius)))

    if cfg.jpeg_quality is not None and 1 <= cfg.jpeg_quality <= 95:
        buf = io.BytesIO()
        im.save(buf, format="JPEG", quality=int(cfg.jpeg_quality), optimize=True)
        buf.seek(0)
        im = Image.open(buf).convert("RGB")

    return im


def default_severity_schedule(base_seed: int = 0) -> list[DegradationConfig]:
    """Ordered severities for degradation curves (baseline -> heavy)."""
    return [
        DegradationConfig(name="s0_baseline", seed=base_seed),
        DegradationConfig(
            name="s1_mild",
            downscale_min_side=96,
            gaussian_blur_radius=0.4,
            jpeg_quality=88,
            low_light_factor=0.92,
            gaussian_noise_std=0.01,
            seed=base_seed + 1,
        ),
        DegradationConfig(
            name="s2_medium",
            downscale_min_side=64,
            gaussian_blur_radius=0.8,
            jpeg_quality=75,
            low_light_factor=0.82,
            gaussian_noise_std=0.02,
            seed=base_seed + 2,
        ),
        DegradationConfig(
            name="s3_heavy",
            downscale_min_side=48,
            gaussian_blur_radius=1.2,
            jpeg_quality=60,
            low_light_factor=0.72,
            gaussian_noise_std=0.035,
            seed=base_seed + 3,
        ),
        DegradationConfig(
            name="s4_extreme",
            downscale_min_side=32,
            gaussian_blur_radius=1.6,
            jpeg_quality=45,
            low_light_factor=0.62,
            gaussian_noise_std=0.05,
            grayscale=True,
            seed=base_seed + 4,
        ),
    ]
