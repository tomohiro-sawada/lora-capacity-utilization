"""Pure helpers for optimizer-step diagnostics: gradients, token audit, update ratios.

Kept separate from ``trainer.py`` for unit tests and to keep the training loop readable.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

import torch


@torch.no_grad()
def compute_grad_diagnostics(model: torch.nn.Module) -> dict[str, float]:
    """Global L2 norm of gradients, max abs grad, and nonfinite tensor count.

    Only parameters with ``requires_grad=True`` and a non-None ``grad`` are considered.
    Accumulates on-device and syncs scalars once at the end.
    """
    total_sq: torch.Tensor | None = None
    max_abs: torch.Tensor | None = None
    nonfinite_tensors = 0
    grad_tensors = 0

    for p in model.parameters():
        if not p.requires_grad:
            continue
        g = p.grad
        if g is None:
            continue
        grad_tensors += 1

        if not bool(torch.isfinite(g).all()):
            nonfinite_tensors += 1

        g32 = g.detach().float()
        sq = (g32 * g32).sum()
        mx = g32.abs().max()

        if total_sq is None:
            total_sq = sq
            max_abs = mx
        else:
            total_sq = total_sq + sq
            max_abs = torch.maximum(max_abs, mx)

    if total_sq is None or max_abs is None:
        return {
            "grad/global_norm_l2": 0.0,
            "grad/max_abs": 0.0,
            "grad/nonfinite_tensors": float(nonfinite_tensors),
            "grad/num_tensors_with_grad": float(grad_tensors),
        }

    return {
        "grad/global_norm_l2": float(torch.sqrt(total_sq).item()),
        "grad/max_abs": float(max_abs.item()),
        "grad/nonfinite_tensors": float(nonfinite_tensors),
        "grad/num_tensors_with_grad": float(grad_tensors),
    }


def with_metric_suffix(
    metrics: dict[str, float],
    *,
    suffix: str,
    keys: tuple[str, ...] | None = None,
) -> dict[str, float]:
    """Return a copy of selected metric keys with ``_<suffix>`` appended.

    This is used for pre/post clip gradient diagnostics while preserving the
    default unsuffixed names for the main per-step metrics.
    """
    out: dict[str, float] = {}
    selected_keys = keys if keys is not None else tuple(metrics.keys())
    for key in selected_keys:
        if key not in metrics:
            continue
        out[f"{key}_{suffix}"] = float(metrics[key])
    return out


def count_parameters(model: torch.nn.Module) -> tuple[int, int]:
    """Return (total_numel, trainable_numel)."""
    total = 0
    trainable = 0
    for p in model.parameters():
        n = p.numel()
        total += n
        if p.requires_grad:
            trainable += n
    return total, trainable


@dataclass
class TokenAudit:
    """Accumulate token counts across microbatches for one optimizer step."""

    tokens_processed: int = 0
    tokens_nonpad: int = 0
    tokens_supervised: int = 0

    def update(self, batch: dict[str, torch.Tensor], *, tokens_supervised: int) -> None:
        self.tokens_processed += int(batch["input_ids"].numel())
        self.tokens_nonpad += int(batch["attention_mask"].sum().item())
        self.tokens_supervised += int(tokens_supervised)

    def to_metrics(self) -> dict[str, float]:
        processed = max(1, self.tokens_processed)
        nonpad_fraction = self.tokens_nonpad / processed
        pad_fraction = 1.0 - (self.tokens_nonpad / processed)
        supervised_fraction = self.tokens_supervised / processed
        return {
            "tokens/processed": float(self.tokens_processed),
            "tokens/nonpad": float(self.tokens_nonpad),
            "tokens/supervised": float(self.tokens_supervised),
            "tokens/nonpad_fraction": float(nonpad_fraction),
            "tokens/pad_fraction": float(pad_fraction),
            "tokens/supervised_fraction": float(supervised_fraction),
        }


def _matches_any(name: str, patterns: list[str]) -> bool:
    for pat in patterns:
        if name.startswith(pat):
            return True
        try:
            if re.fullmatch(pat, name):
                return True
        except re.error:
            continue
    return False


class UpdateRatioTracker:
    """Track ||Δw|| / (||w|| + eps) for a small set of parameters matched by patterns."""

    def __init__(
        self,
        model: torch.nn.Module,
        patterns: list[str] | None = None,
    ) -> None:
        self._tracked: list[tuple[str, torch.nn.Parameter]] = []
        for name, p in model.named_parameters():
            if not p.requires_grad:
                continue
            if patterns is None or _matches_any(name, patterns):
                self._tracked.append((name, p))
        self._before: dict[str, torch.Tensor] = {}

    @property
    def num_tracked(self) -> int:
        return len(self._tracked)

    @torch.no_grad()
    def snapshot_before_step(self) -> None:
        self._before = {name: p.detach().clone() for name, p in self._tracked}

    @torch.no_grad()
    def compute_after_step(self, *, eps: float = 1e-12) -> dict[str, float]:
        if not self._tracked:
            return {}

        ratios: list[float] = []
        for name, p in self._tracked:
            w0 = self._before.get(name)
            if w0 is None:
                continue
            w1 = p.detach()
            delta = (w1 - w0).float()
            denom = w0.float().norm() + eps
            ratios.append(float((delta.norm() / denom).item()))

        if not ratios:
            return {}

        r = torch.tensor(ratios)
        ratio_mean = float(r.mean().item())
        return {
            "update_ratio/global": ratio_mean,
            "update/ratio_mean": ratio_mean,
            "update/ratio_max": float(r.max().item()),
            "update/num_tracked_tensors": float(len(ratios)),
        }
