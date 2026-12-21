"""Self-Healing Pixel Grower (heal-nca): a tiny Neural Cellular Automaton."""

from .config import ModelConfig, TrainConfig
from .model import HealNCA, count_parameters
from .sprites import apply_damage, get_sprite, list_sprites, make_seed

__version__ = "0.1.0"

__all__ = [
    "HealNCA",
    "ModelConfig",
    "TrainConfig",
    "apply_damage",
    "count_parameters",
    "get_sprite",
    "list_sprites",
    "make_seed",
    "__version__",
]
