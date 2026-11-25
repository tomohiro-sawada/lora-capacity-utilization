"""Offline contract tests for Aya document source (no Hub download)."""

from __future__ import annotations

from typing import Any

import pytest

from data.datasets.aya_dataset import AyaLanguageDocumentSource


def test_aya_filters_language_and_maps_validation_to_test(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict[str, Any] = {}

    def fake_load_dataset(
        path: str,
        name: str,
        *,
        split: str,
        cache_dir: str | None = None,
        verification_mode: str | None = None,
        streaming: bool = False,
    ):
        del cache_dir, verification_mode, streaming
        captured["path"] = path
        captured["name"] = name
        captured["split"] = split

        rows = [
            {"language": "Hausa", "inputs": "q1", "targets": "r1"},
            {"language": "Indonesian", "inputs": "skip", "targets": "me"},
            {
                "language": "Hausa",
                "prompt": "p2",
                "completion": "c2",
            },
        ]

        class _Iterable:
            def __iter__(self) -> Any:
                return iter(rows)

        return _Iterable()

    monkeypatch.setattr(
        "data.datasets.aya_dataset.load_dataset",
        fake_load_dataset,
    )

    src = AyaLanguageDocumentSource("Hausa")
    serialized = list(src.iter_serialized_documents("validation"))
    assert captured["split"] == "test"
    assert len(serialized) == 2

    seg_docs = list(src.iter_segmented_documents("train"))
    assert len(seg_docs) == 2
    for doc in seg_docs:
        assert any(seg.supervised for seg in doc.segments), (
            "expected at least one supervised segment for assistant_only training"
        )
