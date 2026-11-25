"""LoRA adapter application for policy-specified target modules.

Stage 2/6: apply_lora accepts target_modules (e.g. dense_4h_to_h, dense_h_to_4h).
Base weights are frozen; LoRA B is initialized to zero so ΔW starts at 0.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from peft import LoraConfig, get_peft_model

from model.architecture_spec import get_architecture_spec_for_model
from model.trainable_parameter_policy import (
    collect_trainable_parameter_names,
    lora_target_modules_for_policy,
)

if TYPE_CHECKING:
    from peft import PeftModel
    from transformers import PreTrainedModel


def _lora_param_matches_target_modules(name: str, target_modules: list[str]) -> bool:
    """True if a PEFT LoRA param name refers to one of the target module basenames."""
    return any(f".{tm}." in name for tm in target_modules)


def apply_lora(
    model: PreTrainedModel,
    *,
    target_modules: list[str],
    lora_rank: int,
    lora_alpha: float,
    lora_dropout: float,
) -> PeftModel:
    """Apply LoRA to specified target modules. Base stays frozen.

    Caller must have already applied a trainable-parameter policy to freeze
    base weights. LoRA adapters are added to target_modules; B=0 at init.

    Args:
        model: Causal LM with frozen base weights per policy.
        target_modules: Submodule names to attach LoRA to (e.g. ``dense_4h_to_h``,
            ``down_proj``), matching Hugging Face module basenames.
        lora_rank: LoRA rank r.
        lora_alpha: LoRA scaling α (effective scale α/r).
        lora_dropout: LoRA dropout.

    Returns:
        PeftModel with LoRA adapter params trainable.
    """
    config = LoraConfig(
        r=lora_rank,
        lora_alpha=lora_alpha,
        target_modules=target_modules,
        lora_dropout=lora_dropout,
        bias="none",
        init_lora_weights=True,
    )
    peft_model = get_peft_model(model, config)

    trainable = collect_trainable_parameter_names(peft_model)
    for name in trainable:
        if "lora_" not in name:
            raise AssertionError(
                f"Expected only LoRA adapter params to be trainable, got {name!r}"
            )
        if not _lora_param_matches_target_modules(name, target_modules):
            raise AssertionError(
                f"LoRA param {name!r} is not for expected target_modules {target_modules!r}."
            )

    return peft_model


def apply_lora_to_w_down(
    model: PreTrainedModel,
    *,
    lora_rank: int,
    lora_alpha: float,
    lora_dropout: float,
) -> PeftModel:
    """Apply LoRA only to MLP W_down for the model's architecture."""
    from model.trainable_parameter_policy import get_trainable_parameter_policy

    policy = get_trainable_parameter_policy("mlp_w_down_only")
    policy.apply_to_model(model)
    spec = get_architecture_spec_for_model(model)
    targets = lora_target_modules_for_policy("mlp_w_down_only", spec)
    return apply_lora(
        model,
        target_modules=targets,
        lora_rank=lora_rank,
        lora_alpha=lora_alpha,
        lora_dropout=lora_dropout,
    )
