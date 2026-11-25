"""Trainable parameter policy: which parameters are unfrozen for training.

TrainableParameterPolicy.apply_to_model(model) returns FrozenModelSummary.
MLP and norm targets are resolved from :func:`architecture_spec.get_architecture_spec_for_model`
so the same policy ids (``mlp_w_down_only``, etc.) work for NeoX, Llama, Qwen2, OLMo2, etc.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import torch.nn as nn
from transformers import PreTrainedModel

from model.architecture_spec import (
    ModelArchitectureSpec,
    get_architecture_spec_for_model,
)

# Backward compatibility: NeoX/Pythia MLP suffixes (used by tests and lora_factory assertions).
W_DOWN_MODULE_SUFFIX = ".dense_4h_to_h"
W_UP_MODULE_SUFFIX = ".dense_h_to_4h"
INPUT_LAYERNORM_SUFFIX = ".input_layernorm"
POST_ATTENTION_LAYERNORM_SUFFIX = ".post_attention_layernorm"


def _w_down_suffix(spec: ModelArchitectureSpec) -> str:
    return f".{spec.mlp_w_down_module_name}"


def _w_up_suffix(spec: ModelArchitectureSpec) -> str:
    return f".{spec.mlp_w_up_module_name}"


@dataclass
class FrozenModelSummary:
    """Inspectable summary after applying a trainable parameter policy."""

    trainable_parameter_names: list[str]
    total_num_parameters: int
    trainable_num_parameters: int
    policy_name: str


def collect_trainable_parameter_names(model: nn.Module) -> list[str]:
    """Return the names of all parameters with requires_grad=True."""
    return [name for name, p in model.named_parameters() if p.requires_grad]


def assert_only_expected_trainables(
    trainable_names: list[str],
    *,
    allowed_substrings: tuple[str, ...],
) -> None:
    """Raise AssertionError if any trainable name lacks an allowed substring.

    Use this to enforce that only W_down (or LoRA adapter) params are trainable.
    """
    for name in trainable_names:
        if not any(sub in name for sub in allowed_substrings):
            raise AssertionError(
                f"Trainable parameter {name!r} does not match any of "
                f"{allowed_substrings!r}. Only expected parameters should be trainable."
            )


class TrainableParameterPolicy(Protocol):
    """Protocol for a policy that freezes/unfreezes model parameters."""

    @property
    def policy_name(self) -> str:
        """Human-readable policy identifier."""
        ...

    def apply_to_model(self, model: PreTrainedModel) -> FrozenModelSummary:
        """Apply freezing; unfreeze only allowed parameters. Return summary."""
        ...


def _unfreeze_norm_weights_by_suffixes(
    model: PreTrainedModel, norm_suffixes: tuple[str, ...]
) -> None:
    """Unfreeze ``weight`` on norm modules whose names end with given suffixes.

    Supports ``nn.LayerNorm``, RMSNorm (Llama/Qwen), and other norms that expose
    a trainable ``weight`` parameter.
    """
    for name, module in model.named_modules():
        if not any(
            name.endswith(f".{suf}") or name.endswith(suf) for suf in norm_suffixes
        ):
            # norm_module_suffixes are bare names like "input_layernorm"
            if not any(name.endswith(suf) for suf in norm_suffixes):
                continue
        weight = getattr(module, "weight", None)
        if weight is not None and hasattr(weight, "requires_grad"):
            weight.requires_grad = True


class MlpWDownOnlyFrozenNormsFrozenBiasesPolicy:
    """Unfreeze only MLP W_down weights; freeze all else."""

    def __init__(self) -> None:
        self._policy_name = "mlp_w_down_only_frozen_norms_frozen_biases"

    @property
    def policy_name(self) -> str:
        return self._policy_name

    def apply_to_model(self, model: PreTrainedModel) -> FrozenModelSummary:
        spec = get_architecture_spec_for_model(model)
        w_down = _w_down_suffix(spec)

        for p in model.parameters():
            p.requires_grad = False

        for name, module in model.named_modules():
            if not isinstance(module, nn.Linear):
                continue
            if not name.endswith(w_down):
                continue
            if module.weight is not None:
                module.weight.requires_grad = True

        trainable = collect_trainable_parameter_names(model)
        total = sum(p.numel() for p in model.parameters())
        trainable_count = sum(p.numel() for p in model.parameters() if p.requires_grad)
        return FrozenModelSummary(
            trainable_parameter_names=trainable,
            total_num_parameters=total,
            trainable_num_parameters=trainable_count,
            policy_name=self.policy_name,
        )


class MlpWUpAndWDownFrozenNormsFrozenBiasesPolicy:
    """Unfreeze MLP W_up and W_down; freeze norms (except as below), biases."""

    def __init__(self) -> None:
        self._policy_name = "mlp_w_up_and_w_down_frozen_norms_frozen_biases"

    @property
    def policy_name(self) -> str:
        return self._policy_name

    def apply_to_model(self, model: PreTrainedModel) -> FrozenModelSummary:
        spec = get_architecture_spec_for_model(model)
        w_down = _w_down_suffix(spec)
        w_up = _w_up_suffix(spec)

        for p in model.parameters():
            p.requires_grad = False

        for name, module in model.named_modules():
            if not isinstance(module, nn.Linear):
                continue
            if name.endswith(w_down) or name.endswith(w_up):
                if module.weight is not None:
                    module.weight.requires_grad = True

        trainable = collect_trainable_parameter_names(model)
        total = sum(p.numel() for p in model.parameters())
        trainable_count = sum(p.numel() for p in model.parameters() if p.requires_grad)
        return FrozenModelSummary(
            trainable_parameter_names=trainable,
            total_num_parameters=total,
            trainable_num_parameters=trainable_count,
            policy_name=self.policy_name,
        )


class MlpWDownAndNormsFrozenBiasesPolicy:
    """Unfreeze MLP W_down and configured pre-MLP / attention norms; freeze biases."""

    def __init__(self) -> None:
        self._policy_name = "mlp_w_down_and_norms_frozen_biases"

    @property
    def policy_name(self) -> str:
        return self._policy_name

    def apply_to_model(self, model: PreTrainedModel) -> FrozenModelSummary:
        spec = get_architecture_spec_for_model(model)
        w_down = _w_down_suffix(spec)

        for p in model.parameters():
            p.requires_grad = False

        for name, module in model.named_modules():
            if isinstance(module, nn.Linear):
                if name.endswith(w_down) and module.weight is not None:
                    module.weight.requires_grad = True
            else:
                for suf in spec.norm_module_suffixes:
                    if name.endswith(suf):
                        weight = getattr(module, "weight", None)
                        if weight is not None:
                            weight.requires_grad = True
                        break

        trainable = collect_trainable_parameter_names(model)
        total = sum(p.numel() for p in model.parameters())
        trainable_count = sum(p.numel() for p in model.parameters() if p.requires_grad)
        return FrozenModelSummary(
            trainable_parameter_names=trainable,
            total_num_parameters=total,
            trainable_num_parameters=trainable_count,
            policy_name=self.policy_name,
        )


def _canonical_policy_id(policy_id: str) -> str:
    canonical = {
        "mlp_w_down_only": "mlp_w_down_only_frozen_norms_frozen_biases",
        "mlp_w_down_only_frozen_norms_frozen_biases": "mlp_w_down_only_frozen_norms_frozen_biases",
        "mlp_w_up_and_w_down": "mlp_w_up_and_w_down_frozen_norms_frozen_biases",
        "mlp_w_up_and_w_down_frozen_norms_frozen_biases": "mlp_w_up_and_w_down_frozen_norms_frozen_biases",
        "mlp_w_down_and_norms": "mlp_w_down_and_norms_frozen_biases",
        "mlp_w_down_and_norms_frozen_biases": "mlp_w_down_and_norms_frozen_biases",
    }
    return canonical.get(policy_id, policy_id)


def lora_target_modules_for_policy(
    policy_id: str, spec: ModelArchitectureSpec
) -> list[str]:
    """Return PEFT ``target_modules`` names for the policy and architecture."""
    resolved = _canonical_policy_id(policy_id)
    w_down = spec.mlp_w_down_module_name
    w_up = spec.mlp_w_up_module_name
    if resolved == "mlp_w_down_only_frozen_norms_frozen_biases":
        return [w_down]
    if resolved == "mlp_w_up_and_w_down_frozen_norms_frozen_biases":
        return [w_down, w_up]
    if resolved == "mlp_w_down_and_norms_frozen_biases":
        return [w_down]
    raise ValueError(
        f"Unknown trainable_parameter_policy for LoRA targets: {policy_id!r}"
    )


def get_trainable_parameter_policy(
    policy_id: str,
) -> TrainableParameterPolicy:
    """Return the policy for the given id. Supports short aliases."""
    resolved = _canonical_policy_id(policy_id)
    if resolved == "mlp_w_down_only_frozen_norms_frozen_biases":
        return MlpWDownOnlyFrozenNormsFrozenBiasesPolicy()
    if resolved == "mlp_w_up_and_w_down_frozen_norms_frozen_biases":
        return MlpWUpAndWDownFrozenNormsFrozenBiasesPolicy()
    if resolved == "mlp_w_down_and_norms_frozen_biases":
        return MlpWDownAndNormsFrozenBiasesPolicy()
    raise ValueError(
        f"Unknown trainable_parameter_policy: {policy_id!r}. "
        "Supported: mlp_w_down_only, mlp_w_up_and_w_down, mlp_w_down_and_norms "
        "(and their _frozen_norms_frozen_biases variants)"
    )
