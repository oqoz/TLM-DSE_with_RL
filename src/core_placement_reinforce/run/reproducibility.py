from __future__ import annotations

import os
import random

import torch


def configure_reproducibility(seed: int) -> dict[str, object]:
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(mode=True)
    return {"seed": seed, "torch_deterministic_algorithms": True}
