"""Tests for LocalJsonlDocumentSource and local_jsonl dataset_loader wiring."""

from __future__ import annotations

import json
from pathlib import Path

from data.dataset_loader import create_block_dataset_for_dataset_id
from data.datasets.local_jsonl_dataset import LocalJsonlDocumentSource


def test_local_jsonl_document_source_yields_text(tmp_path: Path) -> None:
    p = tmp_path / "rows.jsonl"
    p.write_text(
        json.dumps({"text": "hello world", "meta": {}})
        + "\n"
        + json.dumps({"text": "second doc", "meta": {}})
        + "\n",
        encoding="utf-8",
    )
    src = LocalJsonlDocumentSource(p)
    docs = list(src.iter_serialized_documents("train"))
    assert docs == ["hello world", "second doc"]
    assert src.dataset_id.startswith("local_jsonl:")
    assert p.as_posix() in src.dataset_id


def test_create_block_dataset_for_local_jsonl_id(
    tmp_path: Path, fake_tokenizer
) -> None:
    """dataset_loader accepts local_jsonl:<path> with absolute path."""
    p = (tmp_path / "t.jsonl").resolve()
    p.write_text(json.dumps({"text": "abcd"}) + "\n", encoding="utf-8")
    dataset_id = f"local_jsonl:{p.as_posix()}"
    ds = create_block_dataset_for_dataset_id(
        dataset_id=dataset_id,
        split_name="train",
        context_length_tokens=8,
        pack_documents_into_blocks=False,
        tokenizer=fake_tokenizer,
        pad_to_context_length=True,
    )
    batch = next(iter(ds))
    assert "input_ids" in batch
    assert "labels" in batch
