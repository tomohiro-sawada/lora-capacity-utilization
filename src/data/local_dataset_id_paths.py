"""Resolve local dataset-id path prefixes to absolute filesystem paths.

This module intentionally stays independent from training/dataloader orchestration
so preflight checks can reuse the same parsing semantics without importing the
full dataset loader stack.
"""

from __future__ import annotations

from pathlib import Path


def _resolve_local_jsonl_path(rest: str) -> Path:
    """Resolve the path segment after ``local_jsonl:``."""
    raw = rest.strip()
    path = Path(raw)
    if not path.is_absolute():
        path = (Path.cwd() / path).resolve()
    else:
        path = path.resolve()
    return path


def _resolve_local_messages_jsonl_path(rest: str) -> Path:
    """Resolve the path segment after ``local_messages_jsonl:``."""
    raw = rest.strip()
    path = Path(raw)
    if not path.is_absolute():
        path = (Path.cwd() / path).resolve()
    else:
        path = path.resolve()
    return path


def resolve_local_dataset_path_for_dataset_id(dataset_id: str) -> Path | None:
    """Return absolute path for local JSONL ids, else ``None``.

    Recognized forms:
    - ``local_jsonl:<path>``
    - ``local_messages_jsonl:<path>``
    """
    normalized_dataset_id = dataset_id.strip()
    if normalized_dataset_id.startswith("local_jsonl:"):
        path_segment = normalized_dataset_id[len("local_jsonl:") :]
        if not path_segment.strip():
            raise ValueError("local_jsonl: requires a non-empty path")
        return _resolve_local_jsonl_path(path_segment)
    if normalized_dataset_id.startswith("local_messages_jsonl:"):
        path_segment = normalized_dataset_id[len("local_messages_jsonl:") :]
        if not path_segment.strip():
            raise ValueError("local_messages_jsonl: requires a non-empty path")
        return _resolve_local_messages_jsonl_path(path_segment)
    return None
