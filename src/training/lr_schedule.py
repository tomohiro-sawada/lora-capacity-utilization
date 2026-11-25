"""Pure LR schedule helpers: warmup and warmup+cosine multipliers for LambdaLR.

Used by the trainer to scale learning rate per optimizer step. The index passed
to each multiplier matches PyTorch ``LambdaLR``'s internal epoch after each
``scheduler.step()`` (0 on the first optimizer update).
"""

from __future__ import annotations

import math


def linear_warmup_multiplier(step_idx: int, warmup_steps: int) -> float:
    """Return LR multiplier for the given step (0-based) and warmup length.

    Semantics:
    - If warmup_steps == 0: always return 1.0 (no warmup).
    - Else: return min(1.0, (step_idx + 1) / warmup_steps) so the first
      optimizer update (step_idx=0) uses 1/warmup_steps of peak LR, and
      after warmup_steps updates the multiplier is 1.0.

    Args:
        step_idx: Zero-based optimizer step index (0 = first step).
        warmup_steps: Number of steps to warm up; 0 means no warmup.

    Returns:
        Multiplier in [0, 1] applied to the peak learning rate.
    """
    if warmup_steps <= 0:
        return 1.0
    return min(1.0, (step_idx + 1) / warmup_steps)


def warmup_cosine_multiplier(
    step_idx: int,
    warmup_steps: int,
    total_optimizer_steps: int,
    min_ratio: float = 0.0,
) -> float:
    """Linear warmup then cosine decay from peak (1.0) down to ``min_ratio``."""
    if total_optimizer_steps < 1:
        raise ValueError(
            f"total_optimizer_steps must be >= 1, got {total_optimizer_steps}"
        )
    if warmup_steps < 0:
        raise ValueError(f"warmup_steps must be non-negative, got {warmup_steps}")
    if warmup_steps > total_optimizer_steps:
        raise ValueError(
            "warmup_steps must be <= total_optimizer_steps, "
            f"got {warmup_steps} > {total_optimizer_steps}"
        )
    if not 0.0 <= min_ratio <= 1.0:
        raise ValueError(f"min_ratio must be in [0, 1], got {min_ratio}")

    if warmup_steps > 0 and step_idx < warmup_steps:
        return linear_warmup_multiplier(step_idx, warmup_steps)

    if step_idx >= total_optimizer_steps - 1:
        return float(min_ratio)

    n_decay = total_optimizer_steps - warmup_steps
    if n_decay <= 0:
        return 1.0

    decay_pos = step_idx - warmup_steps
    denom = max(1, n_decay - 1)
    progress = decay_pos / denom
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return float(min_ratio + (1.0 - min_ratio) * cosine)
