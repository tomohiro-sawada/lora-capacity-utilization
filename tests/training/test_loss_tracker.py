"""Tests for loss tracker (EMA and token-weighted accumulation)."""

from __future__ import annotations

import math
import pytest

from training.loss_tracker import (
    ExponentialMovingAverageTracker,
    TokenLossAccumulator,
)


# --- Tests for ExponentialMovingAverageTracker ---


def test_ema_first_update_initializes_to_value():
    """First update sets EMA to the given value."""
    tracker = ExponentialMovingAverageTracker(beta=0.9)
    out = tracker.update(5.0)
    assert out == 5.0
    assert tracker.current_ema == 5.0


def test_ema_subsequent_updates_smooth():
    """Subsequent updates use beta * ema_prev + (1-beta) * x."""
    tracker = ExponentialMovingAverageTracker(beta=0.5)
    tracker.update(10.0)  # ema = 10
    out = tracker.update(2.0)  # ema = 0.5*10 + 0.5*2 = 6
    assert out == 6.0
    out = tracker.update(2.0)  # ema = 0.5*6 + 0.5*2 = 4
    assert out == 4.0


def test_ema_beta_one_keeps_first_value():
    """beta=1 means EMA never changes after first value."""
    tracker = ExponentialMovingAverageTracker(beta=1.0)
    tracker.update(7.0)
    assert tracker.update(100.0) == 7.0
    assert tracker.update(0.0) == 7.0


def test_ema_invalid_beta_raises():
    """beta outside (0, 1] raises ValueError."""
    with pytest.raises(ValueError, match="beta must be in"):
        ExponentialMovingAverageTracker(beta=0.0)
    with pytest.raises(ValueError, match="beta must be in"):
        ExponentialMovingAverageTracker(beta=1.5)


def test_ema_restore_none_resets_to_uninitialized():
    """restore(None) clears EMA so the next update re-initializes."""
    tracker = ExponentialMovingAverageTracker(beta=0.9)
    tracker.update(3.0)
    tracker.restore(None)
    assert tracker.current_ema is None
    assert tracker.update(5.0) == 5.0


def test_ema_restore_value_preserves_checkpoint():
    """restore() sets EMA to a saved checkpoint value."""
    tracker = ExponentialMovingAverageTracker(beta=0.5)
    tracker.update(10.0)
    tracker.update(2.0)
    saved = tracker.current_ema
    assert saved is not None

    restored = ExponentialMovingAverageTracker(beta=0.5)
    restored.restore(saved)
    assert restored.current_ema == saved


def test_ema_update_with_nan_produces_nan_ema():
    """Passing NaN to update() poisons EMA; callers must not pass NaN.

    Documented contract: trainer must skip batches that would yield NaN loss
    so that EMA is never updated with NaN.
    """
    tracker = ExponentialMovingAverageTracker(beta=0.9)
    tracker.update(1.0)
    tracker.update(float("nan"))
    assert math.isnan(tracker.current_ema)


# --- Tests for TokenLossAccumulator ---


def test_token_loss_accumulator_mean_loss_zero_when_no_updates():
    """mean_loss is 0 when no updates (avoid div by zero)."""
    acc = TokenLossAccumulator()
    assert acc.mean_loss == 0.0
    assert acc.total_tokens == 0
    assert acc.total_loss_sum == 0.0


def test_token_loss_accumulator_single_batch():
    """Single update: mean_loss = loss_sum / tokens."""
    acc = TokenLossAccumulator()
    acc.update(loss_sum=10.0, tokens=100)
    assert acc.mean_loss == 0.1
    assert acc.total_loss_sum == 10.0
    assert acc.total_tokens == 100


def test_token_loss_accumulator_multiple_batches():
    """Multiple updates: mean_loss = total_loss_sum / total_tokens."""
    acc = TokenLossAccumulator()
    acc.update(loss_sum=2.0, tokens=10)
    acc.update(loss_sum=4.0, tokens=20)
    assert acc.total_loss_sum == 6.0
    assert acc.total_tokens == 30
    assert acc.mean_loss == 6.0 / 30
