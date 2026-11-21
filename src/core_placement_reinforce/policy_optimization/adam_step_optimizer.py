from __future__ import annotations

from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from collections.abc import Iterable

ADAM_SECOND_MOMENT_DECAY = 0.999


def build_adam_step_optimizer(
    parameters: Iterable[torch.nn.Parameter], learning_rate: float, momentum: float
) -> torch.optim.Optimizer:
    if not 0.0 <= momentum < 1.0:
        message = f"momentum must be in [0, 1), got {momentum}"
        raise ValueError(message)
    return torch.optim.Adam(parameters, lr=learning_rate, betas=(momentum, ADAM_SECOND_MOMENT_DECAY))
