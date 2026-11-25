"""Iterable training stream cursor state (``num_workers=0`` dataloader).

Training checkpoints store :func:`training.data_cursor.build_data_cursor_state`
next to ``restart_state.pt`` so resume can avoid replaying the entire stream via
``microbatches_consumed_total`` when ``skip_blocks`` is recorded.

Future work: richer cursors for ``mix:`` / buffer-shuffled sources (see plan).
"""

from __future__ import annotations

from typing import Any

DATA_CURSOR_VERSION = 1

KEY_VERSION = "version"
KEY_SKIP_BLOCKS = "skip_blocks"


def build_data_cursor_state(*, skip_blocks: int) -> dict[str, Any]:
    """Return a versioned dict saved under ``TrainerRestartState.data_cursor_state``."""
    return {
        KEY_VERSION: DATA_CURSOR_VERSION,
        KEY_SKIP_BLOCKS: int(skip_blocks),
    }


def skip_blocks_from_state_dict(cursor: dict[str, Any] | None) -> int:
    """Return number of dataset blocks to advance on resume (0 = unset)."""
    if not cursor:
        return 0
    raw = cursor.get(KEY_SKIP_BLOCKS, 0)
    return int(raw) if raw is not None else 0


def should_use_stream_cursor(resume_state: Any | None) -> bool:
    """True when restart state includes a block skip cursor (fast resume path)."""
    if resume_state is None:
        return False
    return (
        skip_blocks_from_state_dict(getattr(resume_state, "data_cursor_state", None))
        > 0
    )
