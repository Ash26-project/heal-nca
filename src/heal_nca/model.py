"""HealNCA: a tiny Neural Cellular Automaton that grows and self-heals pixel art."""

from __future__ import annotations

import torch
from torch import nn
import torch.nn.functional as F

from .config import ModelConfig


def count_parameters(module: nn.Module, trainable_only: bool = True) -> int:
    """Count parameters of ``module`` (trainable ones by default)."""
    return sum(p.numel() for p in module.parameters() if p.requires_grad or not trainable_only)


class HealNCA(nn.Module):
    """Neural Cellular Automaton with fixed Sobel perception and a learned local update rule.

    Every cell holds a ``channels``-vector (RGBA + hidden signals). One step:

    1. **Perceive**: each channel is filtered with fixed 3x3 identity, Sobel-X and Sobel-Y
       kernels (optionally a Laplacian), giving each cell a view of itself and its neighbours.
    2. **Update rule**: a shared two-layer 1x1 convolution MLP proposes a state delta.
    3. **Stochastic fire**: only a random ``fire_rate`` fraction of cells apply the delta.
    4. **Alive mask**: cells without a living cell (alpha > threshold) in their 3x3
       neighbourhood are cleared, before and after the update, so empty space stays empty.

    The final convolution is zero-initialised, so an untrained model is an exact no-op.
    """

    def __init__(self, config: ModelConfig | None = None) -> None:
        super().__init__()
        self.config = config or ModelConfig()
        c = self.config.channels

        identity = torch.tensor([[0.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 0.0]])
        sobel_x = torch.tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]]) / 8.0
        sobel_y = sobel_x.t().contiguous()
        kernels = [identity, sobel_x, sobel_y]
        if self.config.use_laplacian:
            kernels.append(torch.tensor([[1.0, 2.0, 1.0], [2.0, -12.0, 2.0], [1.0, 2.0, 1.0]]) / 8.0)
        # Depthwise: repeat the filter bank once per channel.
        weight = torch.stack(kernels)  # (F, 3, 3)
        weight = weight.repeat(c, 1, 1).unsqueeze(1)  # (C*F, 1, 3, 3)
        self.perception = nn.Conv2d(c, weight.shape[0], 3, padding=1, groups=c, bias=False)
        with torch.no_grad():
            self.perception.weight.copy_(weight)
        self.perception.weight.requires_grad_(False)

        p = self.config.perception_features
        h = self.config.hidden_features
        self.update_in = nn.Conv2d(p, h, 1)
        self.update_out = nn.Conv2d(h, c, 1)
        nn.init.zeros_(self.update_out.weight)
        nn.init.zeros_(self.update_out.bias)

    # ------------------------------------------------------------------ helpers
    def num_parameters(self) -> int:
        """Number of trainable parameters (perception filters are fixed)."""
        return count_parameters(self, trainable_only=True)

    def alive_mask(self, x: torch.Tensor) -> torch.Tensor:
        """``True`` where a cell has a living neighbour (including itself)."""
        alpha = x[:, 3:4]
        return F.max_pool2d(alpha, kernel_size=3, stride=1, padding=1) > self.config.alive_threshold

    def perceive(self, x: torch.Tensor) -> torch.Tensor:
        """Apply the fixed perception filters. Output layout is grouped per channel."""
        return self.perception(x)

    # ------------------------------------------------------------------ forward
    def forward(self, x: torch.Tensor, stochastic: bool = True) -> torch.Tensor:
        """Run one NCA step on a batch ``(B, channels, H, W)`` and return the next state."""
        if x.dim() != 4 or x.shape[1] != self.config.channels:
            raise ValueError(
                f"Expected (B, {self.config.channels}, H, W) state, got {tuple(x.shape)}"
            )
        pre_alive = self.alive_mask(x)
        dx = self.update_out(F.relu(self.update_in(self.perceive(x))))
        if stochastic:
            fire = (torch.rand_like(x[:, :1]) <= self.config.fire_rate).to(x.dtype)
            dx = dx * fire
        x = x + dx
        post_alive = self.alive_mask(x)
        return x * (pre_alive & post_alive).to(x.dtype)

    @torch.no_grad()
    def rollout(self, x: torch.Tensor, steps: int, stochastic: bool = True) -> torch.Tensor:
        """Run ``steps`` NCA steps without tracking gradients."""
        if steps < 0:
            raise ValueError(f"steps must be >= 0, got {steps}")
        for _ in range(steps):
            x = self.forward(x, stochastic=stochastic)
        return x
