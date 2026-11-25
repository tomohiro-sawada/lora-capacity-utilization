"""Compose LM loss with rank penalties into a single training objective.

Total loss = lm_loss + rank_penalty_weight * penalty_term. Sign convention:
penalty_term is a scalar we minimize to maximize effective rank; the trainer
adds it to the LM loss once here.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
import torch

from model.lora_factor_views import iter_lora_factor_views
from training.rank_metric_summary import append_rank_metric_summaries
from training.rank_penalties import penalty_term_for_views
from training.run_config import RunConfig


@dataclass
class ObjectiveTerms:
    """LM loss, penalty term, combined total loss, and optional metrics for logging."""

    lm_loss: torch.Tensor
    penalty_term: torch.Tensor
    total_loss: torch.Tensor
    metrics: dict[str, float]


def _rank_penalty_active(config: RunConfig) -> bool:
    return config.rank_penalty_type != "none" and config.rank_penalty_weight > 0


def should_record_rank_metrics_this_step(config: RunConfig, step: int) -> bool:
    """True when rank metrics should be computed for this optimizer step (cadence + flag)."""
    if not getattr(config, "record_rank_metrics", False):
        return False
    cadence = getattr(config, "rank_metric_every_optimizer_steps", None)
    if cadence is not None and step % cadence != 0:
        return False
    return True


def rank_penalty_warmup_multiplier(config: RunConfig, step: int) -> float:
    """Scale factor in [0, 1] for the *ramp segment* of the rank penalty schedule.

    ``step`` is interpreted as the step **relative to the ramp start** (i.e.
    `step = global_step - rank_penalty_start_step`).

    When ``rank_penalty_warmup_steps`` is 0, returns 1.0 (no ramp). Uses
    ``rank_penalty_schedule_type``:
    ``linear`` → ``min(1, step / W)``; ``cosine`` → ``0.5 * (1 - cos(pi * min(step, W) / W))``.
    """
    w = config.rank_penalty_warmup_steps
    if w <= 0:
        return 1.0
    sched = config.rank_penalty_schedule_type
    if sched == "linear":
        return min(1.0, step / w)
    if sched == "cosine":
        s = min(step, w)
        return 0.5 * (1.0 - math.cos(math.pi * s / w))
    raise ValueError(
        f"rank_penalty_schedule_type must be 'linear' or 'cosine', got {sched!r}"
    )


def effective_rank_penalty_weight(config: RunConfig, step: int) -> float:
    """Effective rank penalty weight at the given (global) optimizer step.

    Supports three schedule families via RunConfig:
    - warmup ramp: start_step=0, initial_weight=None, warmup_steps>0 (implied w0=0)
    - late-start ramp: start_step=S>0, initial_weight=None, warmup_steps>0 (implied w0=0)
    - endgame boost: start_step=S>0, initial_weight=w0>0, warmup_steps>0 (ramp w0→w1)
    """
    if not _rank_penalty_active(config):
        return 0.0
    w1 = float(config.rank_penalty_weight)
    w = int(config.rank_penalty_warmup_steps)
    if w <= 0:
        return w1
    start = int(getattr(config, "rank_penalty_start_step", 0) or 0)
    if config.rank_penalty_initial_weight is not None:
        w0 = float(config.rank_penalty_initial_weight)
    else:
        # Preserve historical behavior: when warmup is enabled, default to ramping from 0.
        w0 = 0.0
    if step < start:
        return w0
    ramp_step = step - start
    mult = rank_penalty_warmup_multiplier(config, ramp_step)
    return w0 + (w1 - w0) * mult


def build_objective_terms(
    config: RunConfig,
    model: torch.nn.Module,
    lm_loss: torch.Tensor,
    step: int,
    *,
    include_rank_diagnostics: bool = False,
) -> ObjectiveTerms:
    """Build total loss and optional metrics from LM loss and config.

    When rank penalty is inactive (none or weight 0), returns
    total_loss = lm_loss and empty penalty metrics.

    When rank penalty is active, total_loss = lm_loss + effective_weight * penalty_term.
    If rank_penalty_warmup_steps > 0, effective_weight follows a ramp schedule that may
    start late (rank_penalty_start_step) and may ramp from a non-zero initial weight
    (rank_penalty_initial_weight). See effective_rank_penalty_weight.
    Set include_rank_diagnostics=True only when logging (e.g. once per step) to avoid
    computing per-module erank/nrank/srank on every micro-step.

    Args:
        config: Validated run config (adaptation_method, rank_penalty_*).
        model: PeftModel with LoRA adapters when penalty is active.
        lm_loss: Scalar LM loss from model forward.
        step: Current optimizer step (for warmup scaling).
        include_rank_diagnostics: If True, include per-module rank metrics in returned metrics.

    Returns:
        ObjectiveTerms with total_loss suitable for backward() and metrics for logging.
    """
    if not _rank_penalty_active(config):
        device = lm_loss.device
        zero = torch.tensor(0.0, device=device, dtype=lm_loss.dtype)
        return ObjectiveTerms(
            lm_loss=lm_loss,
            penalty_term=zero,
            total_loss=lm_loss,
            metrics={},
        )

    views = iter_lora_factor_views(model)
    penalty_tensor, rank_metrics = penalty_term_for_views(
        views,
        penalty_type=config.rank_penalty_type,
        reduction=config.rank_penalty_reduction,
        eps=config.rank_penalty_eps,
        skip_metrics=not include_rank_diagnostics,
    )
    weight = effective_rank_penalty_weight(config, step)
    total_loss = lm_loss + weight * penalty_tensor

    metrics: dict[str, float] = {
        "rank_penalty": (weight * penalty_tensor.detach()).item(),
        "rank_penalty_weight_time": float(weight),
        "rank_penalty_weight_effective": float(weight),
    }
    if include_rank_diagnostics:
        metrics.update(rank_metrics)

    return ObjectiveTerms(
        lm_loss=lm_loss,
        penalty_term=penalty_tensor,
        total_loss=total_loss,
        metrics=metrics,
    )


def get_rank_metrics_for_logging(
    config: RunConfig,
    model: torch.nn.Module,
    step: int,
) -> dict[str, float]:
    """Return per-module rank diagnostics for logging when cadence allows.

    Call only at log time. Returns non-empty only when record_rank_metrics is True
    and (rank_metric_every_optimizer_steps is None or step % cadence == 0).

    Args:
        config: Validated run config.
        model: PeftModel with LoRA adapters.
        step: Current optimizer step (used for cadence).

    Returns:
        Dict of erank_*, nrank_*, srank_* keys for targeted modules, plus
        erank_mean/median/max (and nrank/srank summaries), or empty.
    """
    if config.adaptation_method != "lora":
        return {}
    if not should_record_rank_metrics_this_step(config, step):
        return {}

    views = iter_lora_factor_views(model)
    _, rank_metrics = penalty_term_for_views(
        views,
        penalty_type=config.rank_penalty_type,
        reduction=config.rank_penalty_reduction,
        eps=config.rank_penalty_eps,
        skip_metrics=False,
    )
    return append_rank_metric_summaries(rank_metrics)
