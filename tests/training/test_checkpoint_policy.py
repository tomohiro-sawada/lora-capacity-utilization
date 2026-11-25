"""Tests for checkpoint policies (fixed-step, early stopping)."""

from __future__ import annotations

import pytest

from training.checkpoint_policy import (
    EarlyStoppingPolicy,
    FixedStepCheckpointPolicy,
)


# --- Tests for FixedStepCheckpointPolicy ---


def test_fixed_step_fires_on_multiples():
    """should_checkpoint True when step is multiple of every."""
    policy = FixedStepCheckpointPolicy(every_optimizer_steps=100)
    assert policy.should_checkpoint(0) is False
    assert policy.should_checkpoint(99) is False
    assert policy.should_checkpoint(100) is True
    assert policy.should_checkpoint(200) is True


def test_fixed_step_invalid_every_raises():
    """every_optimizer_steps < 1 raises ValueError."""
    with pytest.raises(ValueError, match="every_optimizer_steps must be >= 1"):
        FixedStepCheckpointPolicy(every_optimizer_steps=0)


# --- Tests for EarlyStoppingPolicy ---


def test_early_stopping_stops_when_loss_at_or_below_threshold():
    """should_stop True when chosen loss <= threshold."""
    policy = EarlyStoppingPolicy(train_loss_threshold=2.0, use_ema=True)
    assert policy.should_stop(loss_raw=3.0, loss_ema=1.5) is True
    assert policy.should_stop(loss_raw=1.0, loss_ema=2.5) is False


def test_early_stopping_uses_raw_when_use_ema_false():
    """When use_ema=False, threshold compared to raw loss."""
    policy = EarlyStoppingPolicy(train_loss_threshold=2.0, use_ema=False)
    assert policy.should_stop(loss_raw=1.5, loss_ema=3.0) is True
    assert policy.should_stop(loss_raw=2.5, loss_ema=1.0) is False
