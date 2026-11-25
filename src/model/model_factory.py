"""Factory for creating causal LM models from a base model ID.

create_causal_lm and create_tokenizer load Hugging Face models; supported
architectures (NeoX, Llama, Qwen2, OLMo2, etc.) are defined in
``architecture_spec``.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM, AutoTokenizer

from model.architecture_spec import get_architecture_spec_for_model
from model.lora_factory import apply_lora
from model.trainable_parameter_policy import (
    get_trainable_parameter_policy,
    lora_target_modules_for_policy,
)
from training.run_config import RunConfig, model_revision_kwargs

if TYPE_CHECKING:
    from transformers import PreTrainedModel, PreTrainedTokenizerBase


def causal_lm_pretrained_kwargs(
    *,
    torch_dtype: torch.dtype | None = None,
    device_map: str | dict | None = None,
    **extra: object,
) -> dict[str, object]:
    """Build kwargs for ``AutoModelForCausalLM.from_pretrained``.

    Transformers >=5.5 deprecates ``torch_dtype`` in favor of ``dtype``.
    Callers pass ``torch_dtype`` here for API compatibility; it is forwarded as
    ``dtype`` when set.
    """
    kwargs: dict[str, object] = dict(extra)
    kwargs["device_map"] = device_map
    if torch_dtype is not None:
        kwargs["dtype"] = torch_dtype
    return kwargs


def create_causal_lm(
    base_model_id: str,
    *,
    torch_dtype: torch.dtype | None = None,
    device_map: str | dict | None = None,
    local_files_only: bool = False,
    revision: str | None = None,
) -> PreTrainedModel:
    """Load a causal LM from Hugging Face.

    Validates ``model.config.model_type`` against
    :func:`architecture_spec.get_architecture_spec_for_model_type`.

    Args:
        base_model_id: Hugging Face model id or local snapshot directory.
        torch_dtype: Optional dtype for model weights.
        device_map: Optional device placement (e.g. "auto", "cuda:0").
        local_files_only: If True, only use local files (no Hub download).
        revision: Optional Hub revision or the commit encoded in a local snapshot path.

    Returns:
        PreTrainedModel for a supported architecture.

    Raises:
        ValueError: If ``model_type`` is missing or unsupported.
    """
    model = AutoModelForCausalLM.from_pretrained(
        base_model_id,
        local_files_only=local_files_only,
        **causal_lm_pretrained_kwargs(torch_dtype=torch_dtype, device_map=device_map),
        **model_revision_kwargs(base_model_id, revision),
    )
    # Side effect: raises if unsupported
    get_architecture_spec_for_model(model)
    return model


def _unfreeze_norms_for_policy_if_needed(
    model: "PreTrainedModel", policy_id: str
) -> None:
    """If policy includes norms (mlp_w_down_and_norms), unfreeze norm weights after LoRA."""
    canonical = {
        "mlp_w_down_and_norms": "mlp_w_down_and_norms_frozen_biases",
        "mlp_w_down_and_norms_frozen_biases": "mlp_w_down_and_norms_frozen_biases",
    }
    if canonical.get(policy_id, policy_id) != "mlp_w_down_and_norms_frozen_biases":
        return
    spec = get_architecture_spec_for_model(model)
    for name, module in model.named_modules():
        for suf in spec.norm_module_suffixes:
            if name.endswith(suf):
                weight = getattr(module, "weight", None)
                if weight is not None:
                    weight.requires_grad = True
                break


def _target_linear_min_in_out_caps(
    *,
    model: "PreTrainedModel",
    target_modules: list[str],
) -> list[tuple[str, int, int, int]]:
    """Collect ``(name, in_features, out_features, min(in,out))`` for targeted linears."""
    caps: list[tuple[str, int, int, int]] = []
    for name, module in model.named_modules():
        if not isinstance(module, nn.Linear):
            continue
        if not any(name.endswith(suf) for suf in target_modules):
            continue
        caps.append(
            (
                name,
                int(module.in_features),
                int(module.out_features),
                min(int(module.in_features), int(module.out_features)),
            ),
        )
    return caps


def infer_max_feasible_lora_rank_for_target_modules(
    *,
    model: "PreTrainedModel",
    target_modules: list[str],
) -> int:
    """Return the maximum LoRA rank allowed by the smallest targeted ``nn.Linear``.

    For each targeted linear, the rank must satisfy ``r <= min(in_features, out_features)``.
    This matches :func:`_validate_lora_rank_against_targets` and is the **authoritative**
    cap for ``max_rank`` / ``max_ranks`` token resolution when a trainable policy is known.
    """
    caps = _target_linear_min_in_out_caps(model=model, target_modules=target_modules)
    if not caps:
        raise ValueError(
            "LoRA rank cap inference: no nn.Linear modules matched "
            f"target_modules={target_modules!r}."
        )
    return min(c[3] for c in caps)


def infer_max_feasible_lora_rank_for_trainable_parameter_policy(
    *,
    base_model_id: str,
    trainable_parameter_policy: str,
    local_files_only: bool = False,
    torch_dtype: torch.dtype | None = None,
    revision: str | None = None,
) -> int:
    """Load the base model once (CPU), infer max feasible LoRA rank for the policy, then unload.

    Used by CLI ``max_rank`` resolution so caps match :func:`build_model_for_run`
    validation for the same ``base_model_id`` and ``trainable_parameter_policy``.
    """
    model = create_causal_lm(
        base_model_id,
        torch_dtype=torch_dtype,
        device_map="cpu",
        local_files_only=local_files_only,
        **model_revision_kwargs(base_model_id, revision),
    )
    try:
        spec = get_architecture_spec_for_model(model)
        target_modules = lora_target_modules_for_policy(
            trainable_parameter_policy, spec
        )
        return infer_max_feasible_lora_rank_for_target_modules(
            model=model,
            target_modules=target_modules,
        )
    finally:
        del model


def _validate_lora_rank_against_targets(
    *,
    model: "PreTrainedModel",
    target_modules: list[str],
    lora_rank: int,
) -> None:
    """Raise ``ValueError`` if ``lora_rank`` exceeds the smallest layer cap."""
    caps = _target_linear_min_in_out_caps(model=model, target_modules=target_modules)
    if not caps:
        raise ValueError(
            "LoRA rank validation: no nn.Linear modules matched "
            f"target_modules={target_modules!r}."
        )
    feasible = min(c[3] for c in caps)
    if lora_rank > feasible:
        sample = sorted(caps, key=lambda t: t[3])[:4]
        raise ValueError(
            f"lora_rank={lora_rank} exceeds maximum feasible LoRA rank {feasible} "
            f"for target_modules={target_modules!r}. "
            f"Smallest-cap layers (name, in, out, min): {sample!r}"
        )


def create_tokenizer(
    base_model_id: str, *, revision: str | None = None
) -> PreTrainedTokenizerBase:
    """Load the tokenizer for a base model. Sets pad_token_id if missing.

    DocumentBlockBuilder expects pad_token_id (fallback to eos_token_id).
    """
    tokenizer_source = base_model_id
    base_path = Path(base_model_id).expanduser()
    if base_path.is_dir():
        tokenizer_root_files = (
            base_path / "tokenizer.json",
            base_path / "tokenizer_config.json",
            base_path / "special_tokens_map.json",
            base_path / "vocab.json",
            base_path / "merges.txt",
            base_path / "spiece.model",
        )
        root_has_tokenizer = any(p.exists() for p in tokenizer_root_files)
        nested = base_path / "tokenizer"
        if (not root_has_tokenizer) and nested.is_dir():
            tokenizer_source = str(nested)

    tokenizer = AutoTokenizer.from_pretrained(
        tokenizer_source, **model_revision_kwargs(base_model_id, revision)
    )
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = (
            tokenizer.eos_token_id if tokenizer.eos_token_id is not None else 0
        )
    return tokenizer


def build_model_for_run(
    config: RunConfig,
    *,
    torch_dtype: torch.dtype | None = None,
    device_map: str | dict | None = None,
) -> PreTrainedModel:
    """Build a model for a run: FF (policy only) or LoRA (policy + adapter).

    Config must be validated (config.validate()) before calling.
    ``config.model_dtype`` selects the loader storage/compute dtype, not AMP.
    An explicit ``torch_dtype`` must match it when both are set. With no config
    dtype, the caller's dtype is preserved; with neither, loader behavior is
    unchanged. No hardware-dependent precision fallback is applied.
    """
    config.validate()
    if config.model_dtype is not None:
        configured_dtype = {
            "float32": torch.float32,
            "float16": torch.float16,
            "bfloat16": torch.bfloat16,
        }[config.model_dtype]
        if torch_dtype is not None and torch_dtype != configured_dtype:
            raise ValueError(
                f"torch_dtype={torch_dtype} conflicts with "
                f"config.model_dtype={config.model_dtype!r}"
            )
        torch_dtype = configured_dtype
    model = create_causal_lm(
        config.base_model_id,
        torch_dtype=torch_dtype,
        device_map=device_map,
        **model_revision_kwargs(config.base_model_id, config.base_model_revision),
    )
    spec = get_architecture_spec_for_model(model)
    policy = get_trainable_parameter_policy(config.trainable_parameter_policy)
    if config.adaptation_method == "ff":
        policy.apply_to_model(model)
        return model
    if config.adaptation_method == "lora":
        policy.apply_to_model(model)
        target_modules = lora_target_modules_for_policy(
            config.trainable_parameter_policy, spec
        )
        assert config.lora_rank is not None
        _validate_lora_rank_against_targets(
            model=model,
            target_modules=target_modules,
            lora_rank=config.lora_rank,
        )
        # ``config.validate()`` above admits only ``adapter_type="standard_lora"``.
        peft_model = apply_lora(
            model,
            target_modules=target_modules,
            lora_rank=config.lora_rank,
            lora_alpha=config.lora_alpha,
            lora_dropout=config.lora_dropout,
        )
        _unfreeze_norms_for_policy_if_needed(
            peft_model, config.trainable_parameter_policy
        )
        return peft_model
    raise ValueError(
        f"adaptation_method must be 'ff' or 'lora', got {config.adaptation_method!r}"
    )
