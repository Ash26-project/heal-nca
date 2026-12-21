"""Built-in 16x16 RGBA pixel-art sprites, seeds, damage masks and terminal previews."""

from __future__ import annotations

import math
import os
import sys
from typing import Final

import numpy as np
import torch
import torch.nn.functional as F

SPRITE_SIZE: Final[int] = 16
PADDING: Final[int] = 2
GRID_SIZE: Final[int] = SPRITE_SIZE + 2 * PADDING  # 20x20 working grid

DAMAGE_MODES: Final[tuple[str, ...]] = ("right", "left", "top", "bottom", "circle")

RGBA = tuple[float, float, float, float]
TRANSPARENT: Final[RGBA] = (0.0, 0.0, 0.0, 0.0)


def _rgb(hex_color: str) -> RGBA:
    """Opaque RGBA colour from a ``#RRGGBB`` string."""
    h = hex_color.lstrip("#")
    r, g, b = (int(h[i : i + 2], 16) / 255.0 for i in (0, 2, 4))
    return (r, g, b, 1.0)


# Each sprite: (palette mapping characters to RGBA, 16 rows of 16 characters).
_SPRITES: Final[dict[str, tuple[dict[str, RGBA], tuple[str, ...]]]] = {
    "heart": (
        {".": TRANSPARENT, "K": _rgb("#4a0b1e"), "R": _rgb("#e0224a"),
         "D": _rgb("#a3123a"), "P": _rgb("#ff8fb0")},
        (
            "................",
            "................",
            "..KKKK..KKKK....",
            ".KPPPRKKRRRRK...",
            "KPPRRRRRRRRRRK..",
            "KPRRRRRRRRRRRK..",
            "KRRRRRRRRRRRRK..",
            "KRRRRRRRRRRRDK..",
            ".KRRRRRRRRRDK...",
            "..KRRRRRRRDK....",
            "...KRRRRRDK.....",
            "....KRRRDK......",
            ".....KRRDK......",
            "......KDK.......",
            ".......K........",
            "................",
        ),
    ),
    "leaf": (
        {
            ".": TRANSPARENT,
            "K": _rgb("#143d1a"),
            "G": _rgb("#3fae4a"),
            "L": _rgb("#8fe07a"),
            "D": _rgb("#257a33"),
            "N": _rgb("#7a4a22"),
        },
        (
            ".............KK.",
            "...........KKLLK",
            "..........KLLLGK",
            ".........KLLLGGK",
            "........KLLLGGGK",
            ".......KLLLGGGGK",
            "......KLLGLGGGGK",
            ".....KLGLGGGGDGK",
            "....KLGLGGGGDDK.",
            "...KLGLGGGDDDK..",
            "..KGLGGGGDDDK...",
            ".KGLGGGDDDDK....",
            ".KGGDDDDDKK.....",
            ".KGDDKKKK.......",
            "KNK.KK..........",
            "KN..............",
        ),
    ),
    "smile": (
        {
            ".": TRANSPARENT,
            "K": _rgb("#5a3b00"),
            "Y": _rgb("#ffd23f"),
            "L": _rgb("#fff1a0"),
            "O": _rgb("#f2a51a"),
            "P": _rgb("#ff8a8a"),
        },
        (
            "................",
            ".....KKKKKK.....",
            "...KKLLLLYYKK...",
            "..KLLLYYYYYYYK..",
            ".KLLYYYYYYYYYYK.",
            ".KLYYYYYYYYYYOK.",
            "KLYYYKKYYKKYYOOK",
            "KLYYYKKYYKKYYOOK",
            "KLYYYYYYYYYYYOOK",
            "KLYPYYYYYYYYPOOK",
            ".KLYKYYYYYYKYOK.",
            ".KLYYKYYYYKYYOK.",
            "..KLYYKKKKYYOK..",
            "...KKYYYYYYKK...",
            ".....KKKKKK.....",
            "................",
        ),
    ),
    "star": (
        {
            ".": TRANSPARENT,
            "K": _rgb("#6b3f00"),
            "Y": _rgb("#ffcc2e"),
            "L": _rgb("#fff4b0"),
            "O": _rgb("#f09a12"),
        },
        (
            "................",
            ".......KK.......",
            ".......KK.......",
            "......KLLK......",
            "......KLYK......",
            ".KKKKKKLYKKKKKK.",
            ".KLLLLLLLYYYYYK.",
            "..KLLLYYYYYYYK..",
            "...KLYYYYYYYK...",
            "....KYYYYYYK....",
            "....KYYYYYYK....",
            "...KYYYKKYYYK...",
            "...KYYK..KYYK...",
            "..KYYK....KYYK..",
            "..KOK......KOK..",
            "..KK........KK..",
        ),
    ),
}


def list_sprites() -> list[str]:
    """Names of the built-in sprites (sorted)."""
    return sorted(_SPRITES)


def get_sprite(name: str, padding: int = PADDING) -> torch.Tensor:
    """Return a built-in sprite as a premultiplied-RGBA tensor ``(4, H, W)`` in ``[0, 1]``.

    The 16x16 sprite is centred on a grid padded by ``padding`` transparent pixels on
    each side (20x20 by default), which keeps the growing pattern away from the border.

    Raises:
        KeyError: if ``name`` is not a built-in sprite.
        ValueError: if ``padding`` is negative.
    """
    key = name.lower()
    if key not in _SPRITES:
        raise KeyError(f"Unknown sprite {name!r}. Available: {', '.join(list_sprites())}")
    if padding < 0:
        raise ValueError(f"padding must be >= 0, got {padding}")
    palette, rows = _SPRITES[key]
    if len(rows) != SPRITE_SIZE or any(len(r) != SPRITE_SIZE for r in rows):
        raise ValueError(f"Sprite {key!r} is not {SPRITE_SIZE}x{SPRITE_SIZE}")
    rgba = np.zeros((SPRITE_SIZE, SPRITE_SIZE, 4), dtype=np.float32)
    for y, row in enumerate(rows):
        for x, ch in enumerate(row):
            if ch not in palette:
                raise ValueError(f"Sprite {key!r} uses undefined colour {ch!r}")
            rgba[y, x] = palette[ch]
    rgba[..., :3] *= rgba[..., 3:4]  # premultiplied alpha (standard for NCAs)
    tensor = torch.from_numpy(rgba).permute(2, 0, 1).contiguous()
    if padding:
        tensor = F.pad(tensor, (padding, padding, padding, padding))
    return tensor


def make_seed(
    batch: int = 1,
    channels: int = 16,
    size: int = GRID_SIZE,
    device: torch.device | str | None = None,
) -> torch.Tensor:
    """Create ``batch`` grids that are empty except for one living seed cell in the centre.

    The seed has alpha and all hidden channels set to 1 and RGB set to 0.
    Returns shape ``(batch, channels, size, size)``.
    """
    if batch < 1 or channels < 4 or size < 1:
        raise ValueError(f"invalid seed shape: batch={batch}, channels={channels}, size={size}")
    seed = torch.zeros(batch, channels, size, size, device=device)
    seed[:, 3:] = 0.0
    seed[:, 3:, size // 2, size // 2] = 1.0
    return seed


def damage_keep_mask(
    mode: str,
    size: int = GRID_SIZE,
    generator: torch.Generator | None = None,
    device: torch.device | str | None = None,
) -> torch.Tensor:
    """Build a ``(1, 1, size, size)`` mask that is 0 where cells are erased and 1 elsewhere.

    Modes: ``right``, ``left``, ``top``, ``bottom`` (erase that half) or ``circle``
    (erase a random disc covering roughly a third of the grid).
    """
    mode = mode.lower()
    if mode not in DAMAGE_MODES:
        raise ValueError(f"Unknown damage mode {mode!r}. Choose from: {', '.join(DAMAGE_MODES)}")
    mask = torch.ones(1, 1, size, size, device=device)
    half = size // 2
    if mode == "right":
        mask[..., :, half:] = 0.0
    elif mode == "left":
        mask[..., :, :half] = 0.0
    elif mode == "top":
        mask[..., :half, :] = 0.0
    elif mode == "bottom":
        mask[..., half:, :] = 0.0
    else:  # circle
        radius = size * 0.3
        lo, hi = int(size * 0.3), int(size * 0.7) + 1
        cy = int(torch.randint(lo, hi, (1,), generator=generator).item())
        cx = int(torch.randint(lo, hi, (1,), generator=generator).item())
        ys = torch.arange(size, dtype=torch.float32, device=device).view(size, 1)
        xs = torch.arange(size, dtype=torch.float32, device=device).view(1, size)
        inside = (ys - cy) ** 2 + (xs - cx) ** 2 <= radius**2
        mask[0, 0][inside] = 0.0
    return mask


def apply_damage(
    state: torch.Tensor,
    mode: str,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Return a copy of ``state`` ``(B, C, H, W)`` with the region given by ``mode`` erased."""
    if state.dim() != 4 or state.shape[-1] != state.shape[-2]:
        raise ValueError(f"Expected square (B, C, H, W) state, got {tuple(state.shape)}")
    mask = damage_keep_mask(mode, state.shape[-1], generator=generator, device=state.device)
    return state * mask


def to_display_rgb(
    rgba: torch.Tensor | np.ndarray, background: tuple[float, float, float] = (1.0, 1.0, 1.0)
) -> np.ndarray:
    """Composite premultiplied RGBA ``(4, H, W)`` over a background colour -> ``(H, W, 3)`` float."""
    arr = rgba.detach().cpu().float() if isinstance(rgba, torch.Tensor) else torch.as_tensor(np.asarray(rgba)).float()
    if arr.dim() == 4:
        arr = arr[0]
    if arr.dim() != 3 or arr.shape[0] < 4:
        raise ValueError(f"Expected (4, H, W) RGBA, got {tuple(arr.shape)}")
    rgb = arr[:3].clamp(0.0, 1.0)
    alpha = arr[3:4].clamp(0.0, 1.0)
    bg = torch.tensor(background, dtype=torch.float32).view(3, 1, 1)
    out = rgb + (1.0 - alpha) * bg
    return out.clamp(0.0, 1.0).permute(1, 2, 0).contiguous().numpy()


def _use_color(color: bool | str) -> bool:
    if isinstance(color, bool):
        return color
    if color == "always":
        return True
    if color == "never":
        return False
    return sys.stdout.isatty() and not os.environ.get("NO_COLOR")


def render_terminal(
    rgba: torch.Tensor | np.ndarray,
    color: bool | str = "auto",
    background: tuple[float, float, float] = (1.0, 1.0, 1.0),
) -> str:
    """Render a ``(4, H, W)`` premultiplied RGBA grid as text.

    With colour, each pixel becomes two ANSI true-colour half-blocks; otherwise a
    simple ASCII shading based on alpha and darkness is used.
    """
    img = to_display_rgb(rgba, background)
    px = np.clip(np.rint(img * 255.0), 0, 255).astype(np.uint8)
    lines: list[str] = []
    if _use_color(color):
        h = px.shape[0]
        for y in range(0, h, 2):
            parts = []
            for x in range(px.shape[1]):
                tr, tg, tb = (int(v) for v in px[y, x])
                br, bg_, bb = (int(v) for v in px[min(y + 1, h - 1), x])
                parts.append(f"\x1b[38;2;{tr};{tg};{tb};48;2;{br};{bg_};{bb}m\u2580")
            lines.append("".join(parts) + "\x1b[0m")
        return "\n".join(lines)
    ramp = " .:-=+*#%@"
    alpha_src = rgba.detach().cpu().float() if isinstance(rgba, torch.Tensor) else torch.as_tensor(np.asarray(rgba)).float()
    if alpha_src.dim() == 4:
        alpha_src = alpha_src[0]
    alpha = alpha_src[3].clamp(0, 1).numpy()
    for y in range(px.shape[0]):
        row = []
        for x in range(px.shape[1]):
            if alpha[y, x] < 0.1:
                row.append(" ")
            else:
                lum = float(img[y, x].mean())
                idx = int(round((1.0 - lum) * (len(ramp) - 2))) + 1
                row.append(ramp[max(1, min(len(ramp) - 1, idx))])
        lines.append("".join(row))
    return "\n".join(lines)


def crop_padding(rgba: torch.Tensor, padding: int = PADDING) -> torch.Tensor:
    """Remove the padding border from a ``(..., H, W)`` grid."""
    if padding <= 0:
        return rgba
    return rgba[..., padding:-padding, padding:-padding]


def psnr_rgba(pred: torch.Tensor, target: torch.Tensor) -> float:
    """PSNR (dB) between RGBA tensors in [0, 1]; ``inf`` if identical."""
    mse = torch.mean((pred.detach().float().clamp(0, 1) - target.detach().float()) ** 2).item()
    if mse == 0.0:
        return math.inf
    return 10.0 * math.log10(1.0 / mse)
