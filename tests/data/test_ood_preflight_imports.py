"""Regression tests for OOD preflight/local dataset-id import wiring."""

from __future__ import annotations

from pathlib import Path


def test_training_ood_preflight_import_succeeds() -> None:
    from training.ood_preflight import validate_ood_eval_preflight

    assert callable(validate_ood_eval_preflight)


def test_dataset_loader_reexports_local_dataset_id_resolver() -> None:
    from data.dataset_loader import resolve_local_dataset_path_for_dataset_id

    assert callable(resolve_local_dataset_path_for_dataset_id)


def test_local_jsonl_relative_path_resolves_from_cwd(tmp_path, monkeypatch) -> None:
    relative_jsonl_path = "relative.jsonl"
    expected_path = (tmp_path / relative_jsonl_path).resolve()
    expected_path.write_text("{}\n", encoding="utf-8")
    monkeypatch.chdir(tmp_path)

    from data.dataset_loader import resolve_local_dataset_path_for_dataset_id

    resolved_path = resolve_local_dataset_path_for_dataset_id(
        f"local_jsonl:{relative_jsonl_path}"
    )
    assert resolved_path is not None
    assert resolved_path == expected_path


def test_local_messages_jsonl_absolute_path_resolves_unchanged(tmp_path) -> None:
    absolute_messages_path = (tmp_path / "messages.jsonl").resolve()
    absolute_messages_path.write_text('{"messages":[]}\n', encoding="utf-8")

    from data.dataset_loader import resolve_local_dataset_path_for_dataset_id

    resolved_path = resolve_local_dataset_path_for_dataset_id(
        f"local_messages_jsonl:{absolute_messages_path.as_posix()}"
    )
    assert resolved_path is not None
    assert resolved_path == Path(absolute_messages_path)
