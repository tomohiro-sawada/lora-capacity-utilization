"""Reproducibility: random seed control for training runs.

Centralizes torch/numpy/random seed setting so trainer and data loaders
are deterministic when RunConfig.random_seed is used.
"""

from __future__ import annotations

import random


def set_global_seed(seed: int, *, seed_cuda: bool = True) -> None:
    """Set Python random, numpy, and torch seeds for reproducible runs.

    Call at the start of training so that model init, data shuffling,
    and dropout are deterministic. CUDA seeding is optional so CPU-only
    workflows (especially tests) can skip expensive CUDA availability checks.

    Args:
        seed: Integer seed value (e.g. from RunConfig.random_seed).
        seed_cuda: If True, seed CUDA generators when CUDA is available.
    """
    random.seed(seed)
    try:
        import numpy as np

        np.random.seed(seed)
    except ImportError:
        pass
    import torch

    torch.manual_seed(seed)
    if seed_cuda and torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
