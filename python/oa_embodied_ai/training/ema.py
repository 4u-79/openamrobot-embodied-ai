# SPDX-License-Identifier: MIT
"""Exponential Moving Average (EMA) shadow weights for ACT checkpoints."""

from __future__ import annotations

import math
from collections.abc import Iterator
from contextlib import contextmanager

import torch
from torch import nn


class ModelEMA:
    """Maintain exponential moving average shadow copies of model state tensors."""

    def __init__(self, model: nn.Module, decay: float = 0.999) -> None:
        if (
            isinstance(decay, bool)
            or not isinstance(decay, (int, float))
            or not math.isfinite(decay)
            or not 0.0 < decay < 1.0
        ):
            raise ValueError("EMA decay must be in (0.0, 1.0)")
        self.decay = float(decay)
        self.shadow: dict[str, torch.Tensor] = {
            name: tensor.detach().clone() for name, tensor in model.state_dict().items()
        }

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        """Update shadow tensors from the current model state."""
        decay = self.decay
        one_minus_decay = 1.0 - decay
        for name, current in model.state_dict().items():
            target = self.shadow[name]
            if torch.is_floating_point(target):
                target.mul_(decay).add_(
                    current.detach().to(target.device), alpha=one_minus_decay
                )
            else:
                target.copy_(current.detach().to(target.device))

    def state_dict(self) -> dict[str, torch.Tensor]:
        """Return a cloned state_dict of the EMA shadow tensors."""
        return {name: tensor.clone() for name, tensor in self.shadow.items()}

    def load_state_dict(self, state_dict: dict[str, torch.Tensor]) -> None:
        """Restore EMA shadow tensors from a saved state_dict."""
        if set(state_dict.keys()) != set(self.shadow.keys()):
            raise ValueError("EMA state_dict keys do not match model shadow keys")
        for name, target in self.shadow.items():
            target.copy_(
                state_dict[name].detach().to(device=target.device, dtype=target.dtype)
            )

    @contextmanager
    def applied_to(self, model: nn.Module) -> Iterator[None]:
        """Temporarily swap EMA shadow weights onto model, restoring originals afterwards."""
        original = {
            name: tensor.detach().clone() for name, tensor in model.state_dict().items()
        }
        model.load_state_dict(self.shadow, strict=True)
        try:
            yield
        finally:
            model.load_state_dict(original, strict=True)
