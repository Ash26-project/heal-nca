"""Grow, damage and heal demo for a trained HealNCA, plus the ``heal-nca-heal`` CLI."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import torch

from .model import HealNCA
from .sprites import (
    DAMAGE_MODES,
    PADDING,
    apply_damage,
    crop_padding,
    get_sprite,
    list_sprites,
    make_seed,
    psnr_rgba,
    render_terminal,
)
from .train import load_checkpoint
from .utils import get_logger, make_strip, rgba_to_image, resolve_device, save_image, set_seed


@dataclass
class HealDemoResult:
    target: torch.Tensor
    grown: torch.Tensor
    damaged: torch.Tensor
    healed: torch.Tensor
    grown_psnr: float
    healed_psnr: float
    files: list[Path]


def run_heal_demo(
    model: HealNCA,
    sprite: str,
    channels: int = 16,
    output_dir: str | Path = "outputs/heart",
    grow_steps: int = 48,
    heal_steps: int = 64,
    damage: str = "right",
    upscale: int = 4,
    color: str = "auto",
    seed: int = 0,
    crop: bool = False,
) -> HealDemoResult:
    """Grow a sprite from one seed cell, erase part of it, let it heal, and save images."""
    if damage not in DAMAGE_MODES:
        raise ValueError(f"Unknown damage mode {damage!r}. Choose from: {', '.join(DAMAGE_MODES)}")
    if grow_steps < 0 or heal_steps < 0:
        raise ValueError("grow_steps and heal_steps must be >= 0")
    log = get_logger()
    set_seed(seed)
    device = next(model.parameters()).device
    model.eval()

    target = get_sprite(sprite).to(device)
    size = target.shape[-1]
    gen = torch.Generator().manual_seed(seed + 1)

    with torch.no_grad():
        grown = model.rollout(make_seed(1, channels, size, device=device), grow_steps)
        damaged = apply_damage(grown, damage, generator=gen)
        healed = model.rollout(damaged.clone(), heal_steps)

    grown_psnr = psnr_rgba(grown[:, :4], target)
    healed_psnr = psnr_rgba(healed[:, :4], target)

    panels = {"target": target, "grown": grown[0, :4], "damaged": damaged[0, :4], "healed": healed[0, :4]}
    if crop:
        panels = {k: crop_padding(v, PADDING) for k, v in panels.items()}

    for name in ("grown", "damaged", "healed"):
        log.info(f"\n{name.capitalize()}:")
        log.info(render_terminal(panels[name], color=color))
    log.info(f"\nGrown vs target PSNR:  {grown_psnr:.2f} dB")
    log.info(f"Healed vs target PSNR: {healed_psnr:.2f} dB")

    out = Path(output_dir)
    files: list[Path] = []
    for name, tensor in panels.items():
        files += save_image(rgba_to_image(tensor, upscale), out / f"{sprite}_{name}")
    strip = make_strip([panels[k] for k in ("target", "grown", "damaged", "healed")], upscale=upscale)
    files += save_image(strip, out / f"{sprite}_strip")
    log.info(f"Saved {len(files)} image files to {out.resolve()} (panels: Target | Grown | Damaged | Healed)")

    return HealDemoResult(
        target=target,
        grown=grown,
        damaged=damaged,
        healed=healed,
        grown_psnr=grown_psnr,
        healed_psnr=healed_psnr,
        files=files,
    )


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="heal-nca-heal",
        description="Load a trained heal-nca checkpoint, grow the sprite, damage it and watch it heal.",
    )
    p.add_argument("--checkpoint", required=True, help="path to <sprite>_model.pt")
    p.add_argument("--sprite", default=None, choices=list_sprites(), help="defaults to the trained sprite")
    p.add_argument("--damage", default="right", choices=DAMAGE_MODES)
    p.add_argument("--grow-steps", type=int, default=None, help="default: value used in training")
    p.add_argument("--heal-steps", type=int, default=None, help="default: value used in training")
    p.add_argument("--upscale", type=int, default=4)
    p.add_argument("--keep-padding", action="store_true", help="(kept for compatibility; the full 20x20 grid is always saved)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="auto", help="auto | cpu | cuda")
    p.add_argument("--color", default="auto", choices=("auto", "always", "never"))
    p.add_argument("--output-dir", default=None, help="default: outputs/<sprite>")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    log = get_logger()
    try:
        device = resolve_device(args.device)
        model, model_config, train_config = load_checkpoint(args.checkpoint, device=device)
        sprite = args.sprite or train_config.sprite
        run_heal_demo(
            model,
            sprite=sprite,
            channels=model_config.channels,
            output_dir=args.output_dir or Path("outputs") / sprite,
            grow_steps=train_config.grow_steps if args.grow_steps is None else args.grow_steps,
            heal_steps=train_config.heal_steps if args.heal_steps is None else args.heal_steps,
            damage=args.damage,
            upscale=args.upscale,
            color=args.color,
            seed=args.seed,
            crop=not args.keep_padding,
        )
    except (ValueError, KeyError, RuntimeError, FileNotFoundError) as exc:
        log.error(f"error: {exc}")
        return 1
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
