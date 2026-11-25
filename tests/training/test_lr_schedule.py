"""Tests for lr_schedule: linear warmup and warmup+cosine multipliers."""

from __future__ import annotations

import pytest

from training.lr_schedule import linear_warmup_multiplier, warmup_cosine_multiplier


def test_linear_warmup_step_zero_warmup_10():
    """step 0 with warmup_steps=10 returns 0.1."""
    assert linear_warmup_multiplier(0, 10) == pytest.approx(0.1)


def test_linear_warmup_step_nine_warmup_10():
    """step 9 with warmup_steps=10 returns 1.0."""
    assert linear_warmup_multiplier(9, 10) == pytest.approx(1.0)


def test_linear_warmup_step_20_warmup_10():
    """step 20 with warmup_steps=10 returns 1.0 (past warmup)."""
    assert linear_warmup_multiplier(20, 10) == pytest.approx(1.0)


def test_linear_warmup_warmup_steps_zero_always_one():
    """warmup_steps=0 returns 1.0 for any step."""
    assert linear_warmup_multiplier(0, 0) == 1.0
    assert linear_warmup_multiplier(100, 0) == 1.0


def test_linear_warmup_ramp():
    """Multiplier ramps linearly from 1/n to 1.0 over n steps."""
    n = 5
    for i in range(n):
        expected = (i + 1) / n
        assert linear_warmup_multiplier(i, n) == pytest.approx(expected)
    assert linear_warmup_multiplier(n, n) == 1.0
    assert linear_warmup_multiplier(n + 10, n) == 1.0


def test_warmup_cosine_no_warmup_first_step_peak():
    """No warmup: first step uses full LR (multiplier 1.0)."""
    assert warmup_cosine_multiplier(0, 0, 10, 0.1) == pytest.approx(1.0)


def test_warmup_cosine_no_warmup_last_step_min():
    """No warmup: last scheduled step hits min_ratio."""
    assert warmup_cosine_multiplier(9, 0, 10, 0.1) == pytest.approx(0.1)


def test_warmup_cosine_with_warmup_then_decay_end():
    """Warmup then cosine: last step is min_ratio."""
    assert warmup_cosine_multiplier(0, 3, 5, 0.0) == pytest.approx(1.0 / 3.0)
    assert warmup_cosine_multiplier(4, 3, 5, 0.0) == pytest.approx(0.0)


def test_warmup_cosine_invalid_min_ratio_raises():
    with pytest.raises(ValueError, match="min_ratio"):
        warmup_cosine_multiplier(0, 0, 5, -0.1)
