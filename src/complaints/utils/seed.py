"""Deterministic seed helpers for reproducibility across CPU/GPU runs."""

from __future__ import annotations

import os
import random

import numpy as np


def set_seed(seed: int = 42, include_torch: bool = False) -> None:
    """Pin Python, NumPy, and optionally PyTorch RNG seeds."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)

    if not include_torch:
        return

    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except (ImportError, OSError):
        pass
