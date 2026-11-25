"""Tests for optimizer_factory: creates correct optimizer from RunConfig."""

from __future__ import annotations

import pytest
import torch

from training.optimizer_factory import create_optimizer
from training.run_config import RunConfig


def _minimal_ff_config(**overrides: object) -> RunConfig:
    """Minimal valid FF config for optimizer tests."""
    defaults = {
        "base_model_id": "EleutherAI/pythia-70m",
        "fine_tuning_dataset_id": "openai/gsm8k",
        "dataset_split_name_train": "train",
        "dataset_split_name_validation": "validation",
        "context_length_tokens": 512,
        "trainable_parameter_policy": "mlp_w_down_only",
        "adaptation_method": "ff",
        "lora_rank": None,
        "lora_alpha": None,
        "lora_dropout": None,
    }
    defaults.update(overrides)
    return RunConfig(**defaults)


def test_create_optimizer_adamw_returns_adamw():
    """optimizer_name='adamw' returns torch.optim.AdamW."""
    config = _minimal_ff_config(optimizer_name="adamw", learning_rate=1e-5)
    config.validate()
    params = [torch.nn.Parameter(torch.zeros(2, 3))]
    opt = create_optimizer(config, params)
    assert isinstance(opt, torch.optim.AdamW)
    assert len(opt.param_groups) == 1
    assert opt.param_groups[0]["lr"] == 1e-5
    assert opt.param_groups[0]["weight_decay"] == config.weight_decay


def test_create_optimizer_sgd_returns_sgd():
    """optimizer_name='sgd' returns torch.optim.SGD."""
    config = _minimal_ff_config(
        optimizer_name="sgd",
        learning_rate=1e-3,
        sgd_momentum=0.9,
        sgd_nesterov=False,
    )
    config.validate()
    params = [torch.nn.Parameter(torch.zeros(2, 3))]
    opt = create_optimizer(config, params)
    assert isinstance(opt, torch.optim.SGD)
    assert len(opt.param_groups) == 1
    assert opt.param_groups[0]["lr"] == 1e-3
    assert opt.param_groups[0]["momentum"] == 0.9
    assert opt.param_groups[0]["nesterov"] is False


def test_create_optimizer_sgd_nesterov():
    """SGD with nesterov=True passes and creates correct optimizer."""
    config = _minimal_ff_config(
        optimizer_name="sgd",
        sgd_momentum=0.9,
        sgd_nesterov=True,
    )
    config.validate()
    params = [torch.nn.Parameter(torch.zeros(2, 3))]
    opt = create_optimizer(config, params)
    assert isinstance(opt, torch.optim.SGD)
    assert opt.param_groups[0]["nesterov"] is True


def test_run_config_nesterov_with_zero_momentum_fails_validation():
    """sgd_nesterov=True with sgd_momentum=0 fails RunConfig.validate()."""
    config = _minimal_ff_config(
        optimizer_name="sgd",
        sgd_momentum=0.0,
        sgd_nesterov=True,
    )
    with pytest.raises(
        ValueError,
        match="sgd_nesterov requires sgd_momentum > 0",
    ):
        config.validate()


def test_run_config_negative_weight_decay_fails_validation():
    """weight_decay < 0 fails RunConfig.validate()."""
    config = _minimal_ff_config(weight_decay=-0.1)
    with pytest.raises(ValueError, match="weight_decay must be non-negative"):
        config.validate()


def test_run_config_invalid_optimizer_name_fails_validation():
    """optimizer_name not 'adamw' or 'sgd' fails validation."""
    config = _minimal_ff_config(optimizer_name="rmsprop")
    with pytest.raises(
        ValueError,
        match="optimizer_name must be 'adamw' or 'sgd'",
    ):
        config.validate()


# --- Tests for LoRA-aware param groups (weight_decay=0 for LoRA params) ---


def _minimal_lora_config(**overrides: object) -> RunConfig:
    """Minimal valid LoRA config for optimizer tests."""
    defaults = {
        "base_model_id": "EleutherAI/pythia-70m",
        "fine_tuning_dataset_id": "openai/gsm8k",
        "dataset_split_name_train": "train",
        "dataset_split_name_validation": "validation",
        "context_length_tokens": 512,
        "trainable_parameter_policy": "mlp_w_down_only",
        "adaptation_method": "lora",
        "lora_rank": 4,
        "lora_alpha": 8.0,
        "lora_dropout": 0.0,
        "weight_decay": 0.01,
    }
    defaults.update(overrides)
    return RunConfig(**defaults)


class _FakeModule(torch.nn.Module):
    """Fake module with LoRA-like named parameters for testing."""

    def __init__(self):
        super().__init__()
        # Simulates LoRA adapter params
        self.lora_A = torch.nn.Parameter(torch.zeros(4, 8))
        self.lora_B = torch.nn.Parameter(torch.zeros(8, 4))
        # Simulates other trainable params (e.g., base model params if unfrozen)
        self.base_weight = torch.nn.Parameter(torch.zeros(8, 8))


def test_lora_optimizer_splits_param_groups_by_name():
    """LoRA mode: lora_ params get WD=0, other trainable params get WD from config."""
    config = _minimal_lora_config(
        optimizer_name="adamw",
        weight_decay=0.05,
        learning_rate=1e-4,
    )
    config.validate()

    module = _FakeModule()
    trainable = [p for p in module.parameters() if p.requires_grad]

    opt = create_optimizer(
        config,
        trainable,
        named_params=module.named_parameters(),
    )

    assert isinstance(opt, torch.optim.AdamW)
    # Should have 2 param groups: LoRA (WD=0) and other (WD=0.05)
    assert len(opt.param_groups) == 2

    lora_group = None
    other_group = None
    for group in opt.param_groups:
        if group["weight_decay"] == 0.0:
            lora_group = group
        else:
            other_group = group

    assert lora_group is not None, "Should have a LoRA group with WD=0"
    assert other_group is not None, "Should have an other group with WD from config"

    assert len(lora_group["params"]) == 2  # lora_A, lora_B
    assert len(other_group["params"]) == 1  # base_weight
    assert other_group["weight_decay"] == 0.05


def test_lora_optimizer_without_named_params_uses_flat_params():
    """LoRA mode without named_params falls back to flat param list."""
    config = _minimal_lora_config(
        optimizer_name="adamw",
        weight_decay=0.01,
    )
    config.validate()

    module = _FakeModule()
    trainable = [p for p in module.parameters() if p.requires_grad]

    # No named_params provided
    opt = create_optimizer(config, trainable)

    assert isinstance(opt, torch.optim.AdamW)
    # Should have 1 param group (flat)
    assert len(opt.param_groups) == 1
    assert opt.param_groups[0]["weight_decay"] == 0.01


def test_ff_optimizer_ignores_named_params():
    """FF mode: even with named_params, uses flat param list (no LoRA grouping)."""
    config = _minimal_ff_config(
        optimizer_name="adamw",
        weight_decay=0.01,
    )
    config.validate()

    module = _FakeModule()
    trainable = [p for p in module.parameters() if p.requires_grad]

    # named_params provided but should be ignored for FF
    opt = create_optimizer(
        config,
        trainable,
        named_params=module.named_parameters(),
    )

    assert isinstance(opt, torch.optim.AdamW)
    # Should have 1 param group (flat) since adaptation_method != "lora"
    assert len(opt.param_groups) == 1
    assert opt.param_groups[0]["weight_decay"] == 0.01


def test_lora_optimizer_with_zero_weight_decay_skips_grouping():
    """LoRA mode with WD=0 skips param grouping (no benefit from splitting)."""
    config = _minimal_lora_config(
        optimizer_name="adamw",
        weight_decay=0.0,  # Already zero
    )
    config.validate()

    module = _FakeModule()
    trainable = [p for p in module.parameters() if p.requires_grad]

    opt = create_optimizer(
        config,
        trainable,
        named_params=module.named_parameters(),
    )

    assert isinstance(opt, torch.optim.AdamW)
    # Should have 1 param group (no splitting needed when WD is already 0)
    assert len(opt.param_groups) == 1
    assert opt.param_groups[0]["weight_decay"] == 0.0
