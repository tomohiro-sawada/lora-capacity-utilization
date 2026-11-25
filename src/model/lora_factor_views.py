"""Live LoRA factor views for PEFT LoRA models.

Provides canonical base-weight names, differentiable A/B factors, and scaling
for standard (PEFT) LoRA adapters. Used by rank-penalty and objective code; the
trainer never parses PEFT names.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterator

import torch

# Match PEFT param names: base.lora_A.default.weight or base.lora_B.default.weight
_LORA_PARAM_RE = re.compile(
    r"^(?P<base>.+)\.(lora_A|lora_B)(?:\.(?P<adapter>[^.]+))?\.weight$"
)

# Module suffixes for rank penalties / diagnostics (NeoX + LLaMA-style MLP names).
_ALLOWED_TARGET_SUFFIXES = (
    "dense_4h_to_h",
    "dense_h_to_4h",
    "down_proj",
    "up_proj",
)


def canonical_base_weight_name_from_linear_module_path(module_path: str) -> str:
    """HF base weight key matching :func:`_normalize_base_weight_name` for LoRA checkpoints.

    For a plain causal LM module path from :meth:`named_modules` (for example,
    ``"model.layers.0.mlp.down_proj"`` on Qwen2 or ``"gpt_neox.layers.0.mlp.dense_4h_to_h"`` on NeoX),
    return the same ``base_weight_name`` string inferred from a synthetic PEFT parameter name.

    Canonical keys make dense / FF weights comparable to live adapter factor views.
    """
    synthetic_peft_weight_name = f"base_model.model.{module_path}.lora_A.default.weight"
    out = _normalize_base_weight_name(synthetic_peft_weight_name)
    if not out:
        raise ValueError(
            f"Could not derive canonical base weight name from module path {module_path!r}"
        )
    return out


def _normalize_base_weight_name(param_name: str) -> str:
    """Derive base weight name from a LoRA parameter name.

    PEFT names look like: base_model.model.gpt_neox.layers.0.mlp.dense_4h_to_h.lora_A.default.weight
    We return a normalized form like: model.gpt_neox.layers.0.mlp.dense_4h_to_h.weight
    (or gpt_neox.layers.0.mlp.dense_4h_to_h.weight depending on architecture).
    """
    match = _LORA_PARAM_RE.match(param_name)
    if not match:
        return ""
    base = match.group("base")
    # base is e.g. "base_model.model.gpt_neox.layers.0.mlp.dense_4h_to_h"
    name = f"{base}.weight"
    if name.startswith("base_model.model."):
        name = name[len("base_model.model.") :]
    elif name.startswith("base_model."):
        name = name[len("base_model.") :]
    if name.startswith("layers."):
        name = f"model.{name}"
    while name.startswith("model.model."):
        name = name.replace("model.model.", "model.", 1)
    return name


def _target_kind_from_base_weight_name(base_weight_name: str) -> str:
    """Extract target module basename (e.g. dense_4h_to_h, down_proj) from a weight name."""
    # Prefer longer names first so ``dense_h_to_4h`` does not match ``dense``-substrings.
    for suffix in sorted(_ALLOWED_TARGET_SUFFIXES, key=len, reverse=True):
        if suffix in base_weight_name:
            return suffix
    return ""


@dataclass(frozen=True)
class LoraFactorView:
    """Single LoRA module view: base weight name, A/B factors, and scaling."""

    base_weight_name: str
    lora_a: torch.Tensor
    lora_b: torch.Tensor
    scaling: float
    target_kind: str


def _get_scaling_from_peft_model(peft_model: torch.nn.Module) -> float:
    """Read scaling (alpha / r) from the active adapter config."""
    if not hasattr(peft_model, "peft_config") or not peft_model.peft_config:
        return 1.0
    # Use active adapter or first config
    adapters = getattr(peft_model, "active_adapters", None)
    if adapters and adapters:
        adapter_name = adapters[0] if isinstance(adapters[0], str) else adapters[0].name
        config = peft_model.peft_config.get(adapter_name)
    else:
        config = next(iter(peft_model.peft_config.values()), None)
    if config is None:
        return 1.0
    r = getattr(config, "r", None)
    alpha = getattr(config, "lora_alpha", None)
    if r is None or alpha is None or r == 0:
        return 1.0
    return float(alpha) / float(r)


def iter_lora_factor_views(peft_model: torch.nn.Module) -> Iterator[LoraFactorView]:
    """Yield LoraFactorView for each LoRA-targeted module in the live model.

    Only includes modules whose base weight name contains one of the allowed
    MLP target suffixes (NeoX: ``dense_4h_to_h`` / ``dense_h_to_4h``; LLaMA-style:
    ``down_proj`` / ``up_proj``). Order is deterministic (sorted by
    ``base_weight_name``).

    Args:
        peft_model: A PeftModel with LoRA adapters (e.g. from apply_lora).

    Yields:
        LoraFactorView with base_weight_name, lora_a, lora_b, scaling, target_kind.
    """
    # Parse PEFT LoRA parameter names into (A, B) factor views.
    pairs: dict[str, dict[str, tuple[str, torch.Tensor]]] = {}
    for name, param in peft_model.named_parameters():
        match = _LORA_PARAM_RE.match(name)
        if not match:
            continue
        key = _normalize_base_weight_name(name)
        if not key:
            continue
        if key not in pairs:
            pairs[key] = {}
        is_a = "lora_A" in name
        pairs[key]["A" if is_a else "B"] = (name, param)

    scaling = _get_scaling_from_peft_model(peft_model)

    for base_weight_name in sorted(pairs.keys()):
        entry = pairs[base_weight_name]
        if "A" not in entry or "B" not in entry:
            continue
        target_kind = _target_kind_from_base_weight_name(base_weight_name)
        if not target_kind:
            continue
        _, lora_a = entry["A"]
        _, lora_b = entry["B"]
        yield LoraFactorView(
            base_weight_name=base_weight_name,
            lora_a=lora_a,
            lora_b=lora_b,
            scaling=scaling,
            target_kind=target_kind,
        )
