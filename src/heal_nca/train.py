"""Sample-pool training with damage augmentation for HealNCA, plus the ``heal-nca-train`` CLI."""

from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch

from .config import ModelConfig, TrainConfig
from .model import HealNCA
from .sprites import DAMAGE_MODES, apply_damage, get_sprite, list_sprites, make_seed, render_terminal
from .utils import get_logger, resolve_device, set_seed

CHECKPOINT_FORMAT: int = 1


def rgba_mse_per_sample(state: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Mean squared error on the 4 visible RGBA channels, one value per batch element."""
    return ((state[:, :4] - target[None, :4]) ** 2).flatten(1).mean(1)


def normalize_gradients(model: torch.nn.Module, eps: float = 1e-8) -> None:
    """Divide each parameter's gradient by its own L2 norm (standard NCA stability trick)."""
    for p in model.parameters():
        if p.grad is not None:
            p.grad /= p.grad.norm() + eps


def save_checkpoint(
    path: str | Path,
    model: HealNCA,
    model_config: ModelConfig,
    train_config: TrainConfig,
    history: list[dict[str, float]] | None = None,
) -> Path:
    """Save weights together with the configs needed to rebuild the model."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "format": CHECKPOINT_FORMAT,
            "model_state": {k: v.detach().cpu() for k, v in model.state_dict().items()},
            "model_config": model_config.to_dict(),
            "train_config": train_config.to_dict(),
            "sprite": train_config.sprite,
            "history": history or [],
        },
        out,
    )
    return out


def load_checkpoint(
    path: str | Path, device: torch.device | str = "cpu"
) -> tuple[HealNCA, ModelConfig, TrainConfig]:
    """Load a checkpoint saved by :func:`save_checkpoint`.

    Returns the model in eval mode on ``device``, its ``ModelConfig`` and the ``TrainConfig``.
    """
    ckpt_path = Path(path)
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")
    try:
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    except TypeError:  # older torch without the weights_only argument
        ckpt = torch.load(ckpt_path, map_location="cpu")
    if not isinstance(ckpt, dict) or "model_state" not in ckpt:
        raise ValueError(f"{ckpt_path} is not a heal-nca checkpoint")
    model_config = ModelConfig.from_dict(ckpt.get("model_config", {}))
    train_config = TrainConfig.from_dict(ckpt.get("train_config", {}))
    if "sprite" in ckpt:
        train_config.sprite = ckpt["sprite"]
    model = HealNCA(model_config)
    model.load_state_dict(ckpt["model_state"])
    model.to(device).eval()
    return model, model_config, train_config


@dataclass
class TrainResult:
    model: HealNCA
    model_config: ModelConfig
    train_config: TrainConfig
    history: list[dict[str, float]] = field(default_factory=list)
    checkpoint_path: Path | None = None


class SamplePool:
    """A pool of NCA states that training batches are drawn from and written back to."""

    def __init__(self, size: int, seed_state: torch.Tensor) -> None:
        self.states = seed_state.repeat(size, 1, 1, 1)

    def __len__(self) -> int:
        return self.states.shape[0]

    def sample(self, batch_size: int) -> tuple[torch.Tensor, torch.Tensor]:
        idx = torch.randperm(len(self), device=self.states.device)[:batch_size]
        return idx, self.states[idx].clone()

    def commit(self, idx: torch.Tensor, batch: torch.Tensor) -> None:
        self.states[idx] = batch.detach()


def train(
    model_config: ModelConfig | None = None,
    train_config: TrainConfig | None = None,
    save: bool = True,
) -> TrainResult:
    """Train a HealNCA to grow ``train_config.sprite`` from a single seed and to self-heal."""
    model_config = model_config or ModelConfig()
    cfg = train_config or TrainConfig()
    log = get_logger()

    set_seed(cfg.seed)
    if cfg.threads:
        torch.set_num_threads(cfg.threads)
    device = resolve_device(cfg.device)

    target = get_sprite(cfg.sprite).to(device)
    size = target.shape[-1]
    seed_state = make_seed(1, model_config.channels, size, device=device)

    model = HealNCA(model_config).to(device)
    optimizer = torch.optim.Adam((p for p in model.parameters() if p.requires_grad), lr=cfg.lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=cfg.steps, eta_min=cfg.lr * cfg.min_lr_factor
    )
    pool = SamplePool(cfg.pool_size, seed_state)
    damage_gen = torch.Generator().manual_seed(cfg.seed + 1)

    log.info(
        f"Training HealNCA ({model.num_parameters():,} trainable parameters) on sprite "
        f"'{cfg.sprite}' for {cfg.steps} steps on {device.type}."
    )
    history: list[dict[str, float]] = []
    start = time.perf_counter()

    for step in range(1, cfg.steps + 1):
        idx, batch = pool.sample(cfg.batch_size)

        # Rank by current error (worst first); the worst slot is reset to a fresh seed so
        # the pool never fills up with broken states, and the NCA keeps practising growth.
        with torch.no_grad():
            order = torch.argsort(rgba_mse_per_sample(batch, target), descending=True)
        batch, idx = batch[order], idx[order]
        batch[0] = seed_state[0]

        # Damage augmentation: erase part of 2-3 of the remaining samples so the NCA
        # learns to regenerate missing pieces.
        n_damage = int(torch.randint(cfg.damage_min, cfg.damage_max + 1, (1,)).item())
        for j in range(1, 1 + n_damage):
            mode = DAMAGE_MODES[int(torch.randint(len(DAMAGE_MODES), (1,)).item())]
            batch[j : j + 1] = apply_damage(batch[j : j + 1], mode, generator=damage_gen)

        unroll = int(torch.randint(cfg.min_unroll, cfg.max_unroll + 1, (1,)).item())
        for _ in range(unroll):
            batch = model(batch)

        loss = rgba_mse_per_sample(batch, target).mean()
        if not torch.isfinite(loss):
            raise RuntimeError(f"Non-finite loss at step {step}; try a smaller --lr")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        normalize_gradients(model)
        optimizer.step()
        scheduler.step()
        pool.commit(idx, batch)

        if step == 1 or step % cfg.log_every == 0 or step == cfg.steps:
            loss_val = float(loss.item())
            psnr = math.inf if loss_val == 0 else -10.0 * math.log10(loss_val)
            history.append({"step": step, "loss": loss_val, "psnr": psnr, "lr": scheduler.get_last_lr()[0]})
            log.info(
                f"step {step:5d}/{cfg.steps}  loss {loss_val:.5f}  "
                f"psnr {psnr:6.2f} dB  lr {scheduler.get_last_lr()[0]:.2e}  "
                f"({time.perf_counter() - start:5.1f}s)"
            )
        if cfg.preview_every > 0 and (step % cfg.preview_every == 0 or step == cfg.steps):
            model.eval()
            with torch.no_grad():
                grown = model.rollout(seed_state.clone(), cfg.grow_steps)
            log.info(f"Grown from seed after {cfg.grow_steps} NCA steps:")
            log.info(render_terminal(grown[0], color=cfg.color))
            model.train()

    model.eval()
    result = TrainResult(model=model, model_config=model_config, train_config=cfg, history=history)
    if save:
        out_dir = Path(cfg.output_dir) / cfg.sprite
        ckpt = save_checkpoint(out_dir / f"{cfg.sprite}_model.pt", model, model_config, cfg, history)
        result.checkpoint_path = ckpt
        (out_dir / f"{cfg.sprite}_history.json").write_text(json.dumps(history, indent=2))
        log.info(f"Saved checkpoint to {ckpt}")
    return result


def build_parser() -> argparse.ArgumentParser:
    d = TrainConfig()
    m = ModelConfig()
    p = argparse.ArgumentParser(
        prog="heal-nca-train",
        description="Train a tiny Neural Cellular Automaton to grow and self-heal a pixel-art sprite.",
    )
    p.add_argument("--sprite", default=d.sprite, choices=list_sprites(), help="built-in sprite")
    p.add_argument("--steps", type=int, default=d.steps, help="training steps")
    p.add_argument("--batch-size", type=int, default=d.batch_size)
    p.add_argument("--pool-size", type=int, default=d.pool_size)
    p.add_argument("--lr", type=float, default=d.lr)
    p.add_argument("--channels", type=int, default=m.channels, help="cell state channels")
    p.add_argument("--hidden", type=int, default=m.hidden_features, help="update-rule width")
    p.add_argument("--laplacian", action="store_true", help="add a Laplacian perception filter")
    p.add_argument("--fire-rate", type=float, default=m.fire_rate)
    p.add_argument("--grow-steps", type=int, default=d.grow_steps, help="NCA steps to grow")
    p.add_argument("--heal-steps", type=int, default=d.heal_steps, help="NCA steps to heal")
    p.add_argument("--damage", default=d.damage, choices=DAMAGE_MODES, help="damage for the demo")
    p.add_argument("--seed", type=int, default=d.seed)
    p.add_argument("--device", default=d.device, help="auto | cpu | cuda")
    p.add_argument("--threads", type=int, default=None, help="CPU threads for PyTorch")
    p.add_argument("--log-every", type=int, default=d.log_every)
    p.add_argument("--preview-every", type=int, default=d.preview_every, help="0 disables previews")
    p.add_argument("--upscale", type=int, default=d.upscale, help="nearest-neighbour image scale")
    p.add_argument("--color", default=d.color, choices=("auto", "always", "never"))
    p.add_argument("--output-dir", default=d.output_dir)
    p.add_argument("--no-demo", action="store_true", help="skip the grow/damage/heal demo afterwards")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    log = get_logger()
    try:
        model_config = ModelConfig(
            channels=args.channels,
            hidden_features=args.hidden,
            use_laplacian=args.laplacian,
            fire_rate=args.fire_rate,
        )
        train_config = TrainConfig(
            sprite=args.sprite,
            steps=args.steps,
            batch_size=args.batch_size,
            pool_size=args.pool_size,
            lr=args.lr,
            grow_steps=args.grow_steps,
            heal_steps=args.heal_steps,
            damage=args.damage,
            seed=args.seed,
            device=args.device,
            threads=args.threads,
            log_every=max(1, args.log_every),
            preview_every=args.preview_every,
            upscale=args.upscale,
            color=args.color,
            output_dir=args.output_dir,
        )
        result = train(model_config, train_config)
        if not args.no_demo:
            from .heal import run_heal_demo

            run_heal_demo(
                result.model,
                sprite=args.sprite,
                channels=model_config.channels,
                output_dir=Path(args.output_dir) / args.sprite,
                grow_steps=args.grow_steps,
                heal_steps=args.heal_steps,
                damage=args.damage,
                upscale=args.upscale,
                color=args.color,
                seed=args.seed,
            )
    except (ValueError, KeyError, RuntimeError, FileNotFoundError) as exc:
        log.error(f"error: {exc}")
        return 1
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
