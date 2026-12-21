"""Utilities: seeding, device selection, image writing (PPM + optional PNG) and strips."""

from __future__ import annotations

import logging
import os
import random
from pathlib import Path

import numpy as np
import torch

from .sprites import to_display_rgb


def set_seed(seed: int) -> None:
    """Seed Python, NumPy and PyTorch RNGs for reproducible runs."""
    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)


def resolve_device(name: str = "auto") -> torch.device:
    """Resolve ``auto`` to CUDA when available, else CPU; otherwise validate the name."""
    name = (name or "auto").lower()
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available; use --device cpu or auto")
    return device


def get_logger(name: str = "heal_nca") -> logging.Logger:
    """Return a module logger with a simple stream handler (added only once)."""
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter("%(message)s"))
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
        logger.propagate = False
    return logger


def upscale_nearest(image: np.ndarray, factor: int) -> np.ndarray:
    """Nearest-neighbour enlargement of an ``(H, W, 3)`` image by an integer factor."""
    if factor < 1:
        raise ValueError(f"factor must be >= 1, got {factor}")
    return np.repeat(np.repeat(np.asarray(image), factor, axis=0), factor, axis=1)


def _to_uint8(image: np.ndarray) -> np.ndarray:
    arr = np.asarray(image)
    if arr.ndim != 3 or arr.shape[-1] != 3:
        raise ValueError(f"Expected image of shape (H, W, 3), got {arr.shape}")
    if arr.dtype == np.uint8:
        return arr
    return np.clip(np.rint(arr.astype(np.float64) * 255.0), 0, 255).astype(np.uint8)


def save_ppm(image: np.ndarray, path: str | os.PathLike[str]) -> Path:
    """Write an ``(H, W, 3)`` RGB image as binary PPM (P6) using only the standard library."""
    rgb = _to_uint8(image)
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    height, width = rgb.shape[:2]
    with out.open("wb") as fh:
        fh.write(f"P6\n{width} {height}\n255\n".encode("ascii"))
        fh.write(np.ascontiguousarray(rgb).tobytes())
    return out


def save_png(image: np.ndarray, path: str | os.PathLike[str]) -> Path | None:
    """Write a PNG if Pillow is installed; return ``None`` (without error) otherwise."""
    try:
        from PIL import Image  # type: ignore[import-not-found]
    except ImportError:
        return None
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(_to_uint8(image), mode="RGB").save(out)
    return out


def save_image(image: np.ndarray, stem: str | os.PathLike[str]) -> list[Path]:
    """Save ``image`` as ``<stem>.ppm`` and, if Pillow is available, ``<stem>.png``."""
    stem = Path(stem)
    written = [save_ppm(image, stem.with_suffix(".ppm"))]
    png = save_png(image, stem.with_suffix(".png"))
    if png is not None:
        written.append(png)
    return written


def rgba_to_image(rgba: torch.Tensor | np.ndarray, upscale: int = 4) -> np.ndarray:
    """Composite a premultiplied RGBA grid over white and enlarge it for viewing."""
    return upscale_nearest(to_display_rgb(rgba), upscale)


def make_strip(
    panels: list[torch.Tensor | np.ndarray],
    upscale: int = 4,
    gap: int = 2,
    gap_color: tuple[float, float, float] = (0.75, 0.75, 0.78),
) -> np.ndarray:
    """Place RGBA panels side by side with thin separators -> ``(H, W, 3)`` float image."""
    if not panels:
        raise ValueError("make_strip needs at least one panel")
    images = [rgba_to_image(p, upscale) for p in panels]
    height = images[0].shape[0]
    if any(img.shape[0] != height for img in images):
        raise ValueError("all panels must have the same height")
    gap_px = max(0, gap * upscale)
    sep = np.empty((height, gap_px, 3), dtype=np.float32)
    sep[...] = gap_color
    pieces: list[np.ndarray] = []
    for i, img in enumerate(images):
        if i:
            pieces.append(sep)
        pieces.append(img.astype(np.float32))
    return np.concatenate(pieces, axis=1)
