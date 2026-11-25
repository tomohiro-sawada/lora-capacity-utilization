"""Roundtrip coverage for trainer restart-state serialization and RNG restore."""

from __future__ import annotations

import random
from pathlib import Path

import torch

from training.restart_state import (
    TrainerRestartState,
    capture_rng_state,
    restore_rng_state,
    load_restart_state,
    save_restart_state,
)


def test_restart_state_roundtrip_and_rng_restore(tmp_path: Path) -> None:
    random.seed(7)
    torch.manual_seed(7)
    py_state, torch_state, cuda_state = capture_rng_state()
    expected_random = random.random()
    expected_torch = torch.rand(1).item()

    state = TrainerRestartState(
        step=12,
        tokens_seen=3456,
        completed_epochs=3,
        microbatches_consumed_total=91,
        optimizer_state_dict={"lr": 1e-4},
        lr_scheduler_state_dict={"last_epoch": 12},
        ema_value=1.23,
        last_checkpointed_step=12,
        python_rng_state=py_state,
        torch_rng_state=torch_state,
        cuda_rng_state_all=cuda_state,
        data_cursor_state={"version": 1, "skip_blocks": 91},
    )
    path = tmp_path / "restart_state.pt"
    save_restart_state(path, state)
    loaded = load_restart_state(path)

    assert loaded.step == 12
    assert loaded.tokens_seen == 3456
    assert loaded.completed_epochs == 3
    assert loaded.microbatches_consumed_total == 91
    assert loaded.optimizer_state_dict == {"lr": 1e-4}
    assert loaded.lr_scheduler_state_dict == {"last_epoch": 12}
    assert loaded.last_checkpointed_step == 12
    assert loaded.data_cursor_state == {"version": 1, "skip_blocks": 91}

    restore_rng_state(loaded)
    assert random.random() == expected_random
    assert torch.rand(1).item() == expected_torch
