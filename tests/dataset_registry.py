"""Session-scoped registry for offline dataset ids used by training tests.

``tests/conftest.py`` publishes the value from the ``tiny_local_jsonl_dataset_id``
session fixture so helpers and :class:`training.run_config.RunConfig` instances can
stay valid under strict ``fine_tuning_dataset_id`` validation without threading the
fixture through every test signature.
"""

from __future__ import annotations

_tiny_local_jsonl_dataset_id: str | None = None


def set_tiny_local_jsonl_dataset_id(dataset_id: str) -> None:
    """Called once per pytest session from ``tests/conftest.py``."""
    global _tiny_local_jsonl_dataset_id
    if not dataset_id.strip():
        raise ValueError("dataset_id must be non-empty")
    _tiny_local_jsonl_dataset_id = dataset_id


def get_tiny_local_jsonl_dataset_id() -> str:
    """Return the session ``local_jsonl:`` id, or raise if the session hook did not run."""
    if _tiny_local_jsonl_dataset_id is None:
        raise RuntimeError(
            "Tiny local JSONL dataset id was not registered. "
            "Ensure tests/conftest.py session autouse fixture runs (pytest collection issue)."
        )
    return _tiny_local_jsonl_dataset_id
