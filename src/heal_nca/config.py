"""Configuration dataclasses for the Self-Healing Pixel Grower (heal-nca)."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass
class ModelConfig:
    """Architecture of the Neural Cellular Automaton.

    Attributes:
        channels: Total cell-state channels (4 visible RGBA + hidden signalling channels).
        hidden_features: Width of the hidden 1x1 convolution in the update rule.
        use_laplacian: Also perceive with a 3x3 Laplacian filter (4 filters instead of 3).
        fire_rate: Probability that a cell updates on a given step (asynchronous updates).
        alive_threshold: Alpha threshold used by the alive mask.
    """

    channels: int = 16
    hidden_features: int = 96
    use_laplacian: bool = False
    fire_rate: float = 0.5
    alive_threshold: float = 0.1

    def __post_init__(self) -> None:
        if self.channels < 4:
            raise ValueError(f"channels must be >= 4 (RGBA), got {self.channels}")
        if self.hidden_features < 1:
            raise ValueError(f"hidden_features must be >= 1, got {self.hidden_features}")
        if not 0.0 < self.fire_rate <= 1.0:
            raise ValueError(f"fire_rate must be in (0, 1], got {self.fire_rate}")
        if not 0.0 <= self.alive_threshold < 1.0:
            raise ValueError(f"alive_threshold must be in [0, 1), got {self.alive_threshold}")

    @property
    def perception_features(self) -> int:
        """Number of perception features fed to the update rule."""
        return (4 if self.use_laplacian else 3) * self.channels

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ModelConfig":
        known = {f for f in cls.__dataclass_fields__}
        return cls(**{k: v for k, v in data.items() if k in known})


@dataclass
class TrainConfig:
    """Training hyper-parameters and output settings."""

    sprite: str = "heart"
    steps: int = 1000
    batch_size: int = 8
    pool_size: int = 128
    lr: float = 2e-3
    min_lr_factor: float = 0.1
    min_unroll: int = 64
    max_unroll: int = 96
    damage_min: int = 2
    damage_max: int = 3
    grow_steps: int = 48
    heal_steps: int = 64
    damage: str = "right"
    seed: int = 0
    device: str = "auto"
    threads: int | None = None
    log_every: int = 50
    preview_every: int = 250
    upscale: int = 4
    color: str = "auto"
    output_dir: str = "outputs"
    extra: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.steps < 1:
            raise ValueError(f"steps must be >= 1, got {self.steps}")
        if self.batch_size < 2:
            raise ValueError(f"batch_size must be >= 2 (one slot is the fresh seed), got {self.batch_size}")
        if self.pool_size < self.batch_size:
            raise ValueError(
                f"pool_size ({self.pool_size}) must be >= batch_size ({self.batch_size})"
            )
        if not 1 <= self.min_unroll <= self.max_unroll:
            raise ValueError(
                f"need 1 <= min_unroll <= max_unroll, got {self.min_unroll}, {self.max_unroll}"
            )
        if not 0 <= self.damage_min <= self.damage_max <= self.batch_size - 1:
            raise ValueError(
                "need 0 <= damage_min <= damage_max <= batch_size - 1, got "
                f"{self.damage_min}, {self.damage_max}, batch_size={self.batch_size}"
            )
        if self.lr <= 0:
            raise ValueError(f"lr must be > 0, got {self.lr}")
        if self.upscale < 1:
            raise ValueError(f"upscale must be >= 1, got {self.upscale}")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "TrainConfig":
        known = {f for f in cls.__dataclass_fields__}
        return cls(**{k: v for k, v in data.items() if k in known})
