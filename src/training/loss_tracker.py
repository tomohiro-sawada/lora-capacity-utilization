"""Loss tracking and aggregation for training.

Provides EMA smoothing and token-weighted loss accumulation so the trainer
can report per-token average over non-pad tokens.
"""

from __future__ import annotations


class ExponentialMovingAverageTracker:
    """Tracks exponential moving average of a scalar (e.g. train loss).

    First value initializes the EMA; subsequent updates use
    ema = beta * ema_prev + (1 - beta) * x.
    """

    def __init__(self, beta: float) -> None:
        """Initialize tracker.

        Args:
            beta: Smoothing factor in (0, 1]. Higher = more weight on history.
        """
        if beta <= 0 or beta > 1:
            raise ValueError(f"beta must be in (0, 1], got {beta}")
        self._beta = beta
        self._ema: float | None = None

    def update(self, x: float) -> float:
        """Update EMA with new value; return current EMA.

        First call sets EMA to x. Later calls use standard EMA update.
        """
        if self._ema is None:
            self._ema = x
        else:
            self._ema = self._beta * self._ema + (1.0 - self._beta) * x
        return self._ema

    @property
    def current_ema(self) -> float | None:
        """Current EMA value, or None if no update has been called."""
        return self._ema

    def restore(self, value: float | None) -> None:
        """Restore EMA from checkpoint; None means no EMA has been accumulated yet."""
        self._ema = value


class TokenLossAccumulator:
    """Accumulates loss sum and token count for true per-token mean loss.

    Use when batch sizes or token counts vary; mean_loss = total_loss_sum / total_tokens.
    """

    def __init__(self) -> None:
        self._loss_sum: float = 0.0
        self._token_count: int = 0

    def update(self, loss_sum: float, tokens: int) -> None:
        """Add a batch's loss sum and non-pad token count."""
        self._loss_sum += loss_sum
        self._token_count += tokens

    @property
    def mean_loss(self) -> float:
        """Per-token mean loss (total loss sum / total tokens)."""
        if self._token_count == 0:
            return 0.0
        return self._loss_sum / self._token_count

    @property
    def total_loss_sum(self) -> float:
        """Cumulative loss sum over all updates."""
        return self._loss_sum

    @property
    def total_tokens(self) -> int:
        """Cumulative non-pad token count."""
        return self._token_count
