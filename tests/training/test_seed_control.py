"""Tests for seed control (set_global_seed)."""

from __future__ import annotations

import torch

from training.seed_control import set_global_seed


def test_set_global_seed_produces_deterministic_torch_randint():
    """Same seed yields same torch.randint sequence twice."""
    set_global_seed(42)
    a = torch.randint(0, 1000, (10,))
    set_global_seed(42)
    b = torch.randint(0, 1000, (10,))
    assert (a == b).all(), "Same seed should give identical randint sequence"


def test_set_global_seed_different_seeds_produce_different_sequences():
    """Different seeds yield different torch.randint sequences."""
    set_global_seed(0)
    a = torch.randint(0, 1000, (20,))
    set_global_seed(1)
    b = torch.randint(0, 1000, (20,))
    assert not (a == b).all(), "Different seeds should give different sequences"


def test_set_global_seed_python_random_also_deterministic():
    """Python random module is seeded; same seed gives same sequence."""
    import random

    set_global_seed(123)
    a = [random.random() for _ in range(5)]
    set_global_seed(123)
    b = [random.random() for _ in range(5)]
    assert a == b
