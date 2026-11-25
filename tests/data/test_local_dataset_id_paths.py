"""Unit tests for local dataset-id path resolution helpers."""

from __future__ import annotations

from data.local_dataset_id_paths import resolve_local_dataset_path_for_dataset_id


def test_resolve_local_jsonl_dataset_id(tmp_path) -> None:
    jsonl_path = tmp_path / "records.jsonl"
    jsonl_path.write_text("{}\n", encoding="utf-8")
    dataset_id = f"local_jsonl:{jsonl_path}"
    resolved_path = resolve_local_dataset_path_for_dataset_id(dataset_id)
    assert resolved_path is not None
    assert resolved_path.resolve() == jsonl_path.resolve()


def test_resolve_local_messages_jsonl_dataset_id(tmp_path) -> None:
    messages_jsonl_path = tmp_path / "messages.jsonl"
    messages_jsonl_path.write_text('{"messages":[]}\n', encoding="utf-8")
    dataset_id = f"local_messages_jsonl:{messages_jsonl_path}"
    resolved_path = resolve_local_dataset_path_for_dataset_id(dataset_id)
    assert resolved_path is not None
    assert resolved_path.resolve() == messages_jsonl_path.resolve()


def test_resolve_non_local_dataset_id_returns_none() -> None:
    assert resolve_local_dataset_path_for_dataset_id("openai/gsm8k") is None


def test_resolve_local_dataset_id_empty_tail_raises() -> None:
    try:
        resolve_local_dataset_path_for_dataset_id("local_jsonl: ")
        assert False, "Expected ValueError for empty local_jsonl path tail"
    except ValueError as exc:
        assert "non-empty path" in str(exc)
