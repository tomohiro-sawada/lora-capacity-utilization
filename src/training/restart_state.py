"""Serializable restart state for preemption-safe training resume.

This module captures exactly the mutable trainer/optimizer/scheduler/RNG state
needed to continue a run after SLURM requeue.
"""

from __future__ import annotations

import os
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch


@dataclass
class TrainerRestartState:
    """State snapshot required to resume training at an optimizer-step boundary."""

    step: int
    tokens_seen: int
    completed_epochs: int
    microbatches_consumed_total: int
    optimizer_state_dict: dict[str, Any]
    lr_scheduler_state_dict: dict[str, Any] | None
    ema_value: float | None
    last_checkpointed_step: int
    python_rng_state: object
    torch_rng_state: torch.Tensor
    cuda_rng_state_all: list[torch.Tensor] | None
    # Optional: iterable data stream position (see training.data_cursor).
    data_cursor_state: dict[str, Any] | None = None


def capture_rng_state() -> tuple[object, torch.Tensor, list[torch.Tensor] | None]:
    """Capture Python/Torch/CUDA RNG states for deterministic resume."""
    python_rng_state = random.getstate()
    torch_rng_state = torch.get_rng_state()
    cuda_rng_state_all: list[torch.Tensor] | None = None
    if torch.cuda.is_available():
        cuda_rng_state_all = torch.cuda.get_rng_state_all()
    return python_rng_state, torch_rng_state, cuda_rng_state_all


def restore_rng_state(state: TrainerRestartState) -> None:
    """Restore RNG states from a previously saved restart state."""
    random.setstate(state.python_rng_state)
    torch.set_rng_state(state.torch_rng_state)
    if state.cuda_rng_state_all is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state.cuda_rng_state_all)


def save_restart_state(path: Path, state: TrainerRestartState) -> Path:
    """Serialize restart state to ``path`` using ``torch.save``.

    Resume reads the presence of this file as proof of a complete checkpoint,
    so it is written beside its target and moved into place in one step. A
    save that dies midway leaves the target absent or unchanged.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    try:
        torch.save(state, temporary)
        os.replace(temporary, path)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise
    return path


def load_restart_state(path: Path) -> TrainerRestartState:
    """Load a restart state written by :func:`save_restart_state`."""
    try:
        loaded = torch.load(path, map_location="cpu", weights_only=False)
    except FileNotFoundError:
        raise
    except Exception as exc:
        # A truncated or foreign file surfaces as a zip, pickle or EOF error, or
        # as an OSError from a failed seek that does not name the file.
        # Callers treat ValueError as an unusable checkpoint.
        raise ValueError(f"Unreadable restart state {path}: {exc}") from exc
    if not isinstance(loaded, TrainerRestartState):
        raise TypeError(
            f"Expected TrainerRestartState in {path}, got {type(loaded).__name__}"
        )
    if not hasattr(loaded, "data_cursor_state"):
        object.__setattr__(loaded, "data_cursor_state", None)
    return loaded
