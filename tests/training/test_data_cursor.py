"""Unit tests for iterable stream cursor helpers."""

from __future__ import annotations

import random

import torch

from training.data_cursor import (
    build_data_cursor_state,
    should_use_stream_cursor,
    skip_blocks_from_state_dict,
)
from training.restart_state import TrainerRestartState


def test_skip_blocks_roundtrip() -> None:
    payload = build_data_cursor_state(skip_blocks=42)
    assert skip_blocks_from_state_dict(payload) == 42
    assert not skip_blocks_from_state_dict(None)
    assert skip_blocks_from_state_dict({}) == 0


def test_should_use_stream_cursor() -> None:
    py_rng = random.getstate()
    rs = TrainerRestartState(
        step=1,
        tokens_seen=10,
        completed_epochs=0,
        microbatches_consumed_total=5,
        optimizer_state_dict={},
        lr_scheduler_state_dict=None,
        ema_value=None,
        last_checkpointed_step=1,
        python_rng_state=py_rng,
        torch_rng_state=torch.zeros(1),
        cuda_rng_state_all=None,
        data_cursor_state=build_data_cursor_state(skip_blocks=3),
    )
    assert should_use_stream_cursor(rs)
    rs2 = TrainerRestartState(
        step=1,
        tokens_seen=10,
        completed_epochs=0,
        microbatches_consumed_total=5,
        optimizer_state_dict={},
        lr_scheduler_state_dict=None,
        ema_value=None,
        last_checkpointed_step=1,
        python_rng_state=py_rng,
        torch_rng_state=torch.zeros(1),
        cuda_rng_state_all=None,
        data_cursor_state=None,
    )
    assert not should_use_stream_cursor(rs2)
