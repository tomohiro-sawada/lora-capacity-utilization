"""Pure optimizer factory: creates torch.optim optimizers from RunConfig.

Used by run_train.py to select AdamW vs SGD without branching in the entrypoint.

LoRA-aware param groups: when adaptation_method="lora", LoRA adapter parameters
(names containing "lora_") get weight_decay=0.0, while other trainable params
use weight_decay from config. This follows the common practice of not applying
weight decay to low-rank adapter parameters.
"""

from __future__ import annotations

from collections.abc import Iterator

import torch

from training.run_config import RunConfig


def _build_param_groups_for_lora(
    named_params: Iterator[tuple[str, torch.nn.Parameter]],
    weight_decay: float,
) -> list[dict]:
    """Build param groups: LoRA params (WD=0) vs other trainable (WD from config).

    Args:
        named_params: Iterator of (name, param) for trainable parameters.
        weight_decay: Weight decay for non-LoRA parameters.

    Returns:
        List of param group dicts suitable for optimizer constructors.
    """
    lora_params: list[torch.nn.Parameter] = []
    other_params: list[torch.nn.Parameter] = []

    for name, param in named_params:
        if not param.requires_grad:
            continue
        if "lora_" in name:
            lora_params.append(param)
        else:
            other_params.append(param)

    groups = []
    if lora_params:
        groups.append({"params": lora_params, "weight_decay": 0.0})
    if other_params:
        groups.append({"params": other_params, "weight_decay": weight_decay})

    return groups


def create_optimizer(
    config: RunConfig,
    params: list[torch.nn.Parameter],
    *,
    named_params: Iterator[tuple[str, torch.nn.Parameter]] | None = None,
) -> torch.optim.Optimizer:
    """Create an optimizer for the given parameters based on config.

    When config.adaptation_method == "lora" and named_params is provided,
    creates param groups so LoRA adapter params get weight_decay=0.0.

    Args:
        config: Validated run config (must have optimizer_name in {"adamw", "sgd"}).
        params: Trainable parameters (e.g. model.parameters() where requires_grad=True).
            Used when named_params is None or adaptation_method != "lora".
        named_params: Optional iterator of (name, param) tuples for LoRA-aware
            weight decay. If provided and config.adaptation_method == "lora",
            LoRA params (names containing "lora_") get weight_decay=0.0.

    Returns:
        Configured torch.optim.Optimizer instance.
    """
    # Determine if we should use LoRA-aware param groups
    use_lora_groups = (
        config.adaptation_method == "lora"
        and named_params is not None
        and config.weight_decay > 0.0
    )

    if use_lora_groups:
        param_groups = _build_param_groups_for_lora(
            named_params, weight_decay=config.weight_decay
        )
        # Fall back to flat params if no groups were created
        if not param_groups:
            param_groups = params
    else:
        param_groups = params

    if config.optimizer_name == "adamw":
        return torch.optim.AdamW(
            param_groups,
            lr=config.learning_rate,
            weight_decay=config.weight_decay,
        )
    if config.optimizer_name == "sgd":
        return torch.optim.SGD(
            param_groups,
            lr=config.learning_rate,
            momentum=config.sgd_momentum,
            weight_decay=config.weight_decay,
            nesterov=config.sgd_nesterov,
        )
    raise ValueError(
        f"Unsupported optimizer_name: {config.optimizer_name!r}. Use 'adamw' or 'sgd'."
    )
