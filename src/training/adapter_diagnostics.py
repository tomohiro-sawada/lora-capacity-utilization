"""Diagnostics for adapter-structured updates such as LoRA-style factors."""

from __future__ import annotations

import torch

from model.lora_factor_views import iter_lora_factor_views


def adapter_metric_key(base_weight_name: str) -> str:
    """Return the stable short key used in per-module adapter diagnostics."""
    return base_weight_name.replace(".", "_")[:40]


@torch.no_grad()
def compute_lora_norm_metrics(model: torch.nn.Module) -> dict[str, float]:
    """Return per-layer Frobenius norms for effective LoRA-style updates.

    The effective update is ``scaling * (B @ A)``. Logging that quantity keeps
    diagnostics comparable across adapter implementations with different factor
    parameterizations.
    """
    metrics: dict[str, float] = {}
    for view in iter_lora_factor_views(model):
        key = adapter_metric_key(view.base_weight_name)
        lora_a = view.lora_a.detach().float()
        lora_b = view.lora_b.detach().float()
        effective_update = view.scaling * (lora_b @ lora_a)
        metrics[f"lora_norm/{key}/fro"] = float(effective_update.norm().item())
        metrics[f"lora_norm/{key}/A_fro"] = float(lora_a.norm().item())
        metrics[f"lora_norm/{key}/B_fro"] = float(lora_b.norm().item())
    return metrics
