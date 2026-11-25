"""Tests for Aya Hub document source (prompt/target schema)."""

from __future__ import annotations

from data.datasets.aya_dataset import AyaLanguageDocumentSource
from data.serialization import serialize_query_response, segment_query_response


def test_aya_source_serializes_inputs_targets(monkeypatch) -> None:
    rows = [
        {
            "language": "Hausa",
            "inputs": "What is the capital?",
            "targets": "Abuja is the capital of Nigeria.",
        },
        {
            "language": "English",
            "inputs": "Other",
            "targets": "Other answer",
        },
    ]

    def fake_load_dataset(*args, **kwargs):  # type: ignore[no-untyped-def]
        del args, kwargs
        return rows

    monkeypatch.setattr(
        "data.datasets.aya_dataset.load_dataset",
        fake_load_dataset,
    )

    src = AyaLanguageDocumentSource("Hausa")
    flat = list(src.iter_serialized_documents("train"))
    assert len(flat) == 1
    assert flat[0] == serialize_query_response(
        "What is the capital?",
        "Abuja is the capital of Nigeria.",
    )

    seg_docs = list(src.iter_segmented_documents("train"))
    assert len(seg_docs) == 1
    assert (
        seg_docs[0].flat_text()
        == segment_query_response(
            "What is the capital?",
            "Abuja is the capital of Nigeria.",
        ).flat_text()
    )
    supervised = [s for s in seg_docs[0].segments if s.supervised]
    assert supervised, "Expected supervised response span"


def test_aya_source_falls_back_prompt_completion(monkeypatch) -> None:
    rows = [{"language": "Indonesian", "prompt": "Hi", "completion": "Hello"}]

    def fake_load_dataset(*args, **kwargs):  # type: ignore[no-untyped-def]
        del args, kwargs
        return rows

    monkeypatch.setattr(
        "data.datasets.aya_dataset.load_dataset",
        fake_load_dataset,
    )

    src = AyaLanguageDocumentSource("Indonesian")
    flat = list(src.iter_serialized_documents("train"))
    assert len(flat) == 1
    assert "Hello" in flat[0]
