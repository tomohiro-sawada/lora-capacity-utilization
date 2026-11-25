"""Checkpoint policies: fixed-step intervals and early stopping.

Policies are pure and easy to unit test; trainer calls them each step.
"""

from __future__ import annotations


class FixedStepCheckpointPolicy:
    """Fires on every N optimizer steps."""

    def __init__(self, every_optimizer_steps: int) -> None:
        if every_optimizer_steps < 1:
            raise ValueError(
                f"every_optimizer_steps must be >= 1, got {every_optimizer_steps}"
            )
        self._every = every_optimizer_steps

    def should_checkpoint(self, step: int) -> bool:
        """Return True when step is a multiple of every_optimizer_steps."""
        return step > 0 and step % self._every == 0


class EarlyStoppingPolicy:
    """Stops run when train loss (raw or EMA) is at or below threshold."""

    def __init__(
        self,
        train_loss_threshold: float,
        use_ema: bool = True,
    ) -> None:
        self._threshold = train_loss_threshold
        self._use_ema = use_ema

    def should_stop(self, loss_raw: float, loss_ema: float) -> bool:
        """Return True when chosen loss <= threshold."""
        value = loss_ema if self._use_ema else loss_raw
        return value <= self._threshold
