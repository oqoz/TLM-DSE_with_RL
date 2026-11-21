from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import torch


@dataclass(frozen=True)
class RolloutBatch:
    core_action_indices: torch.Tensor
    log_probabilities: torch.Tensor
    masks_before_each_step: torch.Tensor
    axis_cells: torch.Tensor | None = None
    old_axis_probabilities: torch.Tensor | None = None

    def select_samples(self, sample_mask: torch.Tensor) -> RolloutBatch:
        return RolloutBatch(
            core_action_indices=self.core_action_indices[sample_mask],
            log_probabilities=self.log_probabilities[sample_mask],
            masks_before_each_step=self.masks_before_each_step[sample_mask],
            axis_cells=None if self.axis_cells is None else self.axis_cells[sample_mask],
            old_axis_probabilities=(
                None if self.old_axis_probabilities is None else self.old_axis_probabilities[sample_mask]
            ),
        )
