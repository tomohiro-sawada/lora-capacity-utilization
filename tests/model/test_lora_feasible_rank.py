"""Tests for policy-aware LoRA rank caps from targeted ``nn.Linear`` shapes."""

from __future__ import annotations

import torch.nn as nn

import pytest

from model.model_factory import infer_max_feasible_lora_rank_for_target_modules


def test_infer_max_feasible_lora_rank_for_target_modules_smallest_min_in_out() -> None:
    class Toy(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.layer0_mlp_down_proj = nn.Linear(200, 10)

    model = Toy()
    assert infer_max_feasible_lora_rank_for_target_modules(
        model=model,
        target_modules=["down_proj"],
    ) == min(200, 10)


def test_infer_max_feasible_lora_rank_for_target_modules_no_match_raises() -> None:
    class Toy(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.other = nn.Linear(5, 5)

    model = Toy()
    with pytest.raises(ValueError, match="no nn.Linear modules matched"):
        infer_max_feasible_lora_rank_for_target_modules(
            model=model,
            target_modules=["down_proj"],
        )
